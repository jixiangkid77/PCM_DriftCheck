#!/usr/bin/env python3
"""E8.3: the decision rules of E4 and E8, constant tolerances from an age table, CUSUM rules and
a per-group band with an additive drift term, on the calibration and evaluation arrays of E3.1.

E8 compared the band with exact equality, a constant tolerance, mean tracking and online
variance-adaptive thresholds on the 20 arrays of E3, with the calibration taken on the
same arrays and no intervals. Here every rule is calibrated on the 500 calibration arrays
of E3.1 and evaluated on its evaluation arrays, with two-stage intervals, and the
comparison adds:
  - constant tolerances read from an age table of the calibration ensemble (the entry of
    the last time point, of the same, of the previous and of the next grid point);
  - CUSUM rules: on the residual minus x-bar times a probe residual stored at deployment
    (with the scale of t0, and with the scale growing as the band), and on the probe
    statistic of the same time point (two reference values);
  - a per-group band whose threshold adds the law's growth to the group's t0 spread;
  - the check before the ratio scaling (direct readout) and the probe of E3.2;
  - detection of device offsets on data and checksum columns, of E4's one-device fault
    and of two column faults at six time points: per inference, at a matched false-alarm
    rate, with latencies, and at the group level with a count rule on windows;
  - a configuration on evaluation arrays that no trial run has seen, for the primary claims.

Run from the project root:

    python experiments/E8.3/E8_3_rule_comparison.py              (full run)
    python experiments/E8.3/E8_3_rule_comparison.py --smoke      (pipeline check)
    python experiments/E8.3/E8_3_rule_comparison.py --resume results/E8.3/<runstamp>

Outputs per run: results/E8.3/<runstamp>/{config.json, fpr.csv, contrasts.csv,
detection.csv, det_contrasts.csv, calibration.csv, primary.csv,
records/<configuration>.npz, partial/<configuration>.json}, logs/E8.3/E8.3_<runstamp>.log.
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
from scipy.signal import lfilter  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import checksum, encodings, io_utils  # noqa: E402

from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_1_backtest_scale import (LIB_MODULES, bca_interval, build_array, edges_of,  # noqa: E402
                                 percentile_interval, quantile_from_hist, spreads)
from E3_validity_domain_scan import physics_params  # noqa: E402
from E9_measured_statistics import window_top  # noqa: E402
from E11_false_alarm_control import bca_p  # noqa: E402
from E3_2_config import E32Config  # noqa: E402
from E3_2_ratio_robustness import build_laws  # noqa: E402
from E8_3_config import CONFIGURATIONS, FAULTS, READOUTS, RULES, E83Config  # noqa: E402

KIND = dict(RULES)
CUSUM_RULES = [n for n, k in RULES if k == "cusum"]
CELL_RULES = [n for n, k in RULES if k not in ("exact", "cusum", "band_g_add")]   # two-stage from cells
METRICS = ("fpr", "alarm")
# calibration class of each rule with cells: the statistic whose quantile sets it
CLASS = {"const_t0": "plain", "band": "plain", "band_g": "group", "probe": "probe",
         "ewma_g6": "ewma_g6", "ewma_g10": "ewma_g10", "ewma_p6": "ewma_p6", "ewma_p10": "ewma_p10"}
AGE_IDX = {"const_eol": lambda ti, T: T - 1, "const_age": lambda ti, T: ti,
           "const_age_prev": lambda ti, T: max(ti - 1, 0), "const_age_next": lambda ti, T: min(ti + 1, T - 1)}
CUSUM_K = {"cusum_t0": "k", "cusum_band": "k", "cusum_probe": "k", "cusum_probe_k1": "k1"}


def tag_of(conf):
    sig, off = conf
    return f"b_s{sig:g}_m16_c1" + (f"_eval{off}" if off else "")


# ---------------------------------------------------------------------------
# sequential rules
# ---------------------------------------------------------------------------

def ewma_prev(x, shift, passes):
    """E8's estimator state before each sample: start at the stream mean, `passes` circular
    passes over the last axis, the state preceding sample n on the last pass."""
    alpha = 2.0 ** (-shift)
    n = x.shape[-1]
    v0 = x.mean(axis=-1, keepdims=True)
    xx = np.concatenate([x] * passes, axis=-1)
    y = lfilter([alpha], [1.0, -(1.0 - alpha)], xx, axis=-1, zi=(1.0 - alpha) * v0)[0]
    prev = np.concatenate([v0, y[..., :-1]], axis=-1)
    return prev[..., (passes - 1) * n:]


def ewma_from(x, shift, v_init):
    """The estimator state before each sample of one pass over x, starting from v_init (..., 1)."""
    alpha = 2.0 ** (-shift)
    y = lfilter([alpha], [1.0, -(1.0 - alpha)], x, axis=-1, zi=(1.0 - alpha) * v_init)[0]
    return np.concatenate([v_init, y[..., :-1]], axis=-1)


def ewma_stats(z, shift, passes):
    """z / sqrt(v_prev) per group (g) and pooled over the groups of an array (p); z [..., N, K]. The rule
    thresholds the absolute value."""
    z2 = z * z
    vg = np.swapaxes(ewma_prev(np.swapaxes(z2, -1, -2), shift, passes), -1, -2)
    vp = ewma_prev(z2.mean(axis=-1), shift, passes)[..., None]
    return z / np.sqrt(vg), z / np.sqrt(vp)


def cusum_counts(x, k, hs, want_any=True, want_first=False, windows=()):
    """Two-sided CUSUM with restart: S+ = max(0, (S+ + x) - k), S- = max(0, (S- - x) - k), alarm when
    either exceeds h, both reset to 0 after an alarm, S+ = S- = 0 before the first inference.
    x [..., N] (last axis the inference order), hs (H,). Returns the alarm counts (H, ...), the
    inferences with an alarm in any element of the second-to-last axis (H, ...[:-1]) if want_any,
    the index of the first alarm (H, ...) (N if none) if want_first, and per window length w the alarm
    counts of the non-overlapping windows (H, ..., N // w)."""
    N = x.shape[-1]
    shp = (len(hs),) + x.shape[:-1]
    h = np.asarray(hs, float).reshape((-1,) + (1,) * (len(shp) - 1))
    sp = np.zeros(shp)
    sm = np.zeros(shp)
    cnt = np.zeros(shp, np.int64)
    first = np.full(shp, N, np.int64) if want_first else None
    anyc = np.zeros(shp[:-1], np.int64) if want_any else None
    win = {w: np.zeros(shp + (N // w,), np.int64) for w in windows}
    al = np.empty(shp, bool)
    tmp = np.empty(shp, bool)
    for n in range(N):
        xn = x[..., n]
        np.add(sp, xn, out=sp)
        np.subtract(sp, k, out=sp)
        np.maximum(sp, 0.0, out=sp)
        np.subtract(sm, xn, out=sm)
        np.subtract(sm, k, out=sm)
        np.maximum(sm, 0.0, out=sm)
        np.greater(sp, h, out=al)
        np.greater(sm, h, out=tmp)
        np.logical_or(al, tmp, out=al)
        cnt += al
        if want_first:
            np.copyto(first, n, where=al & (first == N))
        if want_any:
            anyc += al.any(axis=-1)
        for w, c_ in win.items():
            if n // w < c_.shape[-1]:
                c_[..., n // w] += al
        np.copyto(sp, 0.0, where=al)
        np.copyto(sm, 0.0, where=al)
    return cnt, anyc, first, win


def cusum_h(x, k, target, e83):
    """Smallest h (bisection in log h on [h_min, h_max]) with a pooled alarm rate at most target."""
    tot = x.size

    def rate(h):
        return cusum_counts(x, k, [h], want_any=False)[0].sum() / tot

    if rate(e83.h_min) <= target or rate(e83.h_max) > target:
        raise RuntimeError("the CUSUM threshold is not bracketed by [h_min, h_max]")
    lo, hi = math.log(e83.h_min), math.log(e83.h_max)
    for _ in range(e83.h_bisect):
        mid = 0.5 * (lo + hi)
        if rate(math.exp(mid)) <= target:
            hi = mid
        else:
            lo = mid
    return math.exp(hi)


def interp_counts(counts, log_h, lh):
    """counts on a grid of log h (last axis), linear in log h, at lh (scalar)."""
    j = int(np.searchsorted(log_h, lh, side="right")) - 1
    if j < 0 or j >= len(log_h) - 1:
        if abs(lh - log_h[-1]) < 1e-12:
            return counts[..., -1].astype(np.float64)
        raise ValueError("h outside the stored grid")
    w = (lh - log_h[j]) / (log_h[j + 1] - log_h[j])
    return (1.0 - w) * counts[..., j] + w * counts[..., j + 1]


def h_from_counts(rate, log_h, target, log_rate=False):
    """log h where a decreasing rate on the grid first falls to target, linear in log h (and in log rate if
    log_rate, used on the coarse grid of the matched-rate diagnostic)."""
    below = np.flatnonzero(rate <= target)
    if below.size == 0 or below[0] == 0:
        return None
    j = below[0]
    r0, r1 = rate[j - 1], rate[j]
    if log_rate and r1 > 0:
        w = (math.log(r0) - math.log(target)) / (math.log(r0) - math.log(r1)) if r0 > r1 else 1.0
    else:
        w = (r0 - target) / (r0 - r1) if r0 > r1 else 1.0
    return log_h[j - 1] + w * (log_h[j] - log_h[j - 1])


def above_cells(ctw, cells, log_e, j_lo, F):
    """Exceedances at factor F[b, t] times each threshold from the stored window cells:
    cells (n, T, w), ctw (n, T, w + 1); returns (B, n, T)."""
    B, T = F.shape
    out = np.empty((B, cells.shape[0], T))
    for ti in range(T):
        lq = np.log(F[:, ti])
        j = np.searchsorted(log_e, lq, side="left") - 1
        kk = j + 1 - j_lo
        if (kk < 0).any() or (kk > cells.shape[-1] - 1).any():
            raise ValueError("threshold factor outside the stored cells")
        part = (log_e[j + 1] - lq) / (log_e[j + 1] - log_e[j])
        out[:, :, ti] = (ctw[:, ti, kk + 1] + part[None, :] * cells[:, ti, kk]).T
    return out


def window_counts(al, w):
    """Alarm counts of the non-overlapping windows of length w along the inference axis (axis -2 for
    (..., N, K) alarm arrays)."""
    N = al.shape[-2]
    nw = N // w
    return al[..., :nw * w, :].reshape(al.shape[:-2] + (nw, w, al.shape[-1])).sum(axis=-2)


def kstar_window(hist, alpha):
    """The randomized count rule on the pooled fault-free windows, hist[c] = windows with c alarms (c = 0 ... w):
    k* = the smallest k with a share of windows with at least k alarms at most alpha (k* = w + 1 when even full
    windows exceed alpha), and gamma = (alpha - share(>= k*)) / share(= k* - 1): a window alarms when it holds at
    least k* alarms, and with probability gamma when it holds k* - 1, so the fault-free share is alpha. Returns
    (k*, gamma, share(>= k*))."""
    tot = hist.sum()
    tail = np.append(np.cumsum(hist[::-1])[::-1] / tot, 0.0)      # tail[k] = share with count >= k, k = 0 ... w+1
    k = int(np.flatnonzero(tail <= alpha)[0])
    p_eq = tail[k - 1] - tail[k]
    return k, float((alpha - tail[k]) / p_eq), float(tail[k])


def window_power(counts, kg):
    """Randomized window power per row of window counts (..., windows): share(>= k*) + gamma share(= k* - 1)."""
    k, gam, _ = kg
    return (counts >= k).mean(axis=-1) + gam * (counts == k - 1).mean(axis=-1)


# ---------------------------------------------------------------------------
# one array at one time point
# ---------------------------------------------------------------------------

def array_at(state, layout, X, t, cfg):
    """Residuals, checksum outputs, probe residual, ratio scale and the outputs of group 0's checksum
    column and first data column (for the column faults), rounded as E3.1 and E3.2 store them."""
    C, K = layout.C, layout.K
    M, _ = encodings.effective_matrix(state, layout, float(t), False, cfg)
    Y = X @ M
    r = checksum.residuals(Y, layout).astype(np.float32).astype(np.float64)
    yck = Y[:, C:C + K].astype(np.float32).astype(np.float64)
    py = np.ones((1, X.shape[1])) @ M
    P = checksum.residuals(py, layout).astype(np.float32).astype(np.float64)[0]
    s = float(encodings._ratio_scale(state, float(t), True))
    return {"r": r, "yck": yck, "P": P, "s": s, "y0": Y[:, 0].astype(np.float32).astype(np.float64),
            "py0": float(np.float32(py[0, 0])), "pyck0": float(np.float32(py[0, C])), "M": M}


def stream_rms(Xs, M, layout):
    """RMS per group of the residual on a separate t0 stream of inputs."""
    rs = checksum.residuals(Xs @ M, layout).astype(np.float32).astype(np.float64)
    return np.sqrt((rs * rs).mean(axis=0))


# ---------------------------------------------------------------------------
# one configuration
# ---------------------------------------------------------------------------

def run_configuration(ci_, conf, cfg, e3, e31, e32, e83, p, t_grid, log):
    tc0 = time.perf_counter()
    sig, off = conf
    m, c = e83.m, e83.c
    si = e3.sigma_nu_grid.index(sig)
    T, N = len(t_grid), e31.n_mvm
    K, R, C = cfg.C // m, cfg.R, cfg.C
    lam = c / m
    n_cal, n_eval = e83.n_cal, e83.n_eval
    edges = edges_of(e31)
    log_e = np.log(edges)
    nb = len(edges) + 1
    mid = e31.hist_bins // 2
    lw = build_laws((sig, m, c), e3, e32, p, t_grid)
    rho = {"ratio": np.asarray(lw["base"]["band_ratio"]), "direct": np.asarray(lw["base"]["band_direct"])}
    rho_p = {"ratio": np.asarray(lw["base"]["probe_ratio"]), "direct": np.asarray(lw["base"]["probe_direct"])}
    sig_p0 = float(lw["sig_abs"]["probe_direct"][0])
    kval = {"k": e83.cusum_k, "k1": e83.cusum_k_large}
    tag = tag_of(conf)

    def arrays(cal):
        dev_b = e31.branch_cal_device if cal else e31.branch_eval_device
        in_b = e31.branch_cal_inputs if cal else e31.branch_eval_inputs
        st_b = e83.branch_stream_cal if cal else e83.branch_stream_eval
        base = 0 if cal else off
        for i in range(n_cal if cal else n_eval):
            a = base + i
            state, layout, X = build_array("b", sig, m, c, a, dev_b, in_b, cfg, e3, N)
            Xs = np.random.default_rng(np.random.SeedSequence([e83.seed_base, st_b, a, si])).random(
                (e83.n_stream0, R))
            yield i, state, layout, X, Xs

    def hist_rel(stat, thr):
        return np.bincount(np.searchsorted(thr * edges, stat.ravel(), side="left"), minlength=nb).astype(np.int32)

    # ---------------- calibration ------------------------------------------------------------
    theta, hcal = {}, {}
    store0 = {cl: [] for cl in ("plain", "probe", "group", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10")}
    x0_cal = np.empty((n_cal, K, N))
    q_cal = np.empty((n_cal, K))
    fs = 0.0
    for i, state, layout, X, Xs in arrays(True):
        d = array_at(state, layout, X, 1.0, cfg)
        fs = max(fs, float(np.abs(X @ d["M"]).max()))
        xbar = X.mean(axis=1, keepdims=True)
        q_cal[i] = stream_rms(Xs, d["M"], layout)
        z = d["r"]                                                   # s(t0) = 1: both readouts equal
        zp = d["r"] - xbar * d["P"][None, :]
        store0["plain"].append(np.abs(z))
        store0["probe"].append(np.abs(zp))
        store0["group"].append(np.abs(z) / q_cal[i][None, :])
        for s_ in e83.ewma_shifts:
            ug, up = ewma_stats(z, s_, e83.ewma_passes)
            store0[f"ewma_g{s_}"].append(np.abs(ug))
            store0[f"ewma_p{s_}"].append(np.abs(up))
        x0_cal[i] = (zp / sig_p0).T
    for cl, xs in store0.items():
        theta[cl] = float(np.quantile(np.concatenate([x.ravel() for x in xs]), 1.0 - e3.fpr0))
        hcal[cl] = np.stack([hist_rel(x, theta[cl]) for x in xs])
    del store0
    theta_t = {ro: np.empty(T) for ro in READOUTS}
    hcal_t = {ro: np.empty((n_cal, T, nb), np.int32) for ro in READOUTS}
    for ti, t in enumerate(t_grid):
        vals = {ro: [] for ro in READOUTS}
        for i, state, layout, X, Xs in arrays(True):
            d = array_at(state, layout, X, t, cfg)
            for ro in READOUTS:
                sc = d["s"] if ro == "ratio" else 1.0
                vals[ro].append(np.abs(sc * d["r"]))
        for ro in READOUTS:
            theta_t[ro][ti] = float(np.quantile(np.concatenate([x.ravel() for x in vals[ro]]), 1.0 - e3.fpr0))
            hcal_t[ro][:, ti] = np.stack([hist_rel(x, theta_t[ro][ti]) for x in vals[ro]])
        del vals
    for ro in READOUTS:
        if theta_t[ro][0] != theta["plain"]:
            raise RuntimeError("the t0 entry of the age table differs from theta0")
    # CUSUM: one h per reference value (the CUSUM rules with the same k coincide at t0)
    h_star = {kk: cusum_h(x0_cal, kval[kk], e3.fpr0, e83) for kk in kval}
    hf = np.exp(np.linspace(math.log(e83.h_lo), math.log(e83.h_hi), e83.n_h))
    hf[e83.n_h // 2] = 1.0
    hm = 2.0 ** (np.arange(e83.hm_exp[0], e83.hm_exp[1] + 1) / e83.hm_exp[2])
    h_all = np.unique(np.concatenate([hf, hm]))
    i_f = np.searchsorted(h_all, hf)
    i_m = np.searchsorted(h_all, hm)
    i_1 = int(i_f[e83.n_h // 2])
    ccal = {kk: cusum_counts(x0_cal, kval[kk], h_star[kk] * hf, want_any=False)[0].sum(axis=2).T for kk in kval}
    del x0_cal
    FS = 2.0 * fs
    q_b = {b: FS / 2 ** b for b in e83.adc_bits}
    log.info("config %s: theta0 %.6g, theta_probe %.6g, k_C %.5g, ewma k %s, h %s, theta(t) ratio %s, direct "
             "%s, FS %.5g", tag, theta["plain"], theta["probe"], theta["group"],
             {cl: round(theta[cl], 5) for cl in theta if cl.startswith("ewma")},
             {f"k={kval[kk]:g}": round(h_star[kk], 5) for kk in kval},
             np.round(theta_t["ratio"], 5).tolist(), np.round(theta_t["direct"], 5).tolist(), FS)

    def thr_of(name, ro, ti):
        """Scalar threshold of a rule (band_g on |z| / q_g; band_g_add: thr_add)."""
        if name in AGE_IDX:
            return theta_t[ro][AGE_IDX[name](ti, T)]
        if name == "band":
            return theta["plain"] * rho[ro][ti]
        if name == "band_g":
            return theta["group"] * rho[ro][ti]
        if name == "probe":
            return theta["probe"] * rho_p[ro][ti]
        return theta[CLASS[name]]                                    # const_t0 (plain) and the EWMA rules

    def thr_add(ro, ti, qg):
        """Threshold of band_g_add on |z| / q_g: sqrt(k_C^2 + (theta0 / q_g)^2 (rho(t)^2 - 1))."""
        return np.sqrt(theta["group"] ** 2 + (theta["plain"] / qg) ** 2 * (rho[ro][ti] ** 2 - 1.0))

    def cusum_scale(name, ro, ti):
        if name == "cusum_t0":
            return 1.0
        if name == "cusum_band":
            return rho[ro][ti]
        return rho_p[ro][ti]

    # replicate and jackknife factors of every calibration class, relative to its value
    brng = np.random.default_rng(np.random.SeedSequence([e83.seed_base, e83.branch_bootstrap, ci_]))
    wc_all = np.stack([np.bincount(brng.integers(0, n_cal, n_cal), minlength=n_cal) for _ in range(e31.n_boot)])
    we_all = np.stack([np.bincount(brng.integers(0, n_eval, n_eval), minlength=n_eval)
                       for _ in range(e31.n_boot)]).astype(np.float64)
    fac, fac_jk = {}, {}
    for cl, h in hcal.items():
        tot = h.sum(axis=0)
        fac[cl] = np.array([quantile_from_hist(w @ h, log_e, 1.0 - e3.fpr0) for w in wc_all])
        fac_jk[cl] = np.array([quantile_from_hist(tot - h[j], log_e, 1.0 - e3.fpr0) for j in range(n_cal)])
    for ro in READOUTS:
        h = hcal_t[ro]
        tot = h.sum(axis=0)
        fac[("t", ro)] = np.array([[quantile_from_hist(w @ h[:, ti], log_e, 1.0 - e3.fpr0) for ti in range(T)]
                                   for w in wc_all])
        fac_jk[("t", ro)] = np.array([[quantile_from_hist(tot[ti] - h[j, ti], log_e, 1.0 - e3.fpr0)
                                       for ti in range(T)] for j in range(n_cal)])
    tot_c = float(N * K)
    log_hf = {kk: np.log(h_star[kk] * hf) for kk in kval}
    log_hm = {kk: np.log(h_star[kk] * hm) for kk in kval}
    hb_star, hj_star = {}, {}
    for kk in kval:
        hb = np.empty(e31.n_boot)
        for b, w in enumerate(wc_all):
            lh = h_from_counts((w @ ccal[kk]) / (w.sum() * tot_c), log_hf[kk], e3.fpr0)
            hb[b] = math.exp(lh) if lh is not None else float("nan")
        ctot = ccal[kk].sum(axis=0)
        hj = np.empty(n_cal)
        for j in range(n_cal):
            lh = h_from_counts((ctot - ccal[kk][j]) / ((n_cal - 1) * tot_c), log_hf[kk], e3.fpr0)
            hj[j] = math.exp(lh) if lh is not None else float("nan")
        hb_star[kk], hj_star[kk] = hb, hj

    def factors(name, ro):
        """Replicate (B, T) and jackknife (n_cal, T) threshold factors of a rule with cells."""
        if name in AGE_IDX:
            idx = [AGE_IDX[name](ti, T) for ti in range(T)]
            return fac[("t", ro)][:, idx], fac_jk[("t", ro)][:, idx]
        cl = CLASS[name]
        return np.repeat(fac[cl][:, None], T, axis=1), np.repeat(fac_jk[cl][:, None], T, axis=1)

    win = {}
    for name in CELL_RULES:
        for ro in READOUTS:
            fb, fj = factors(name, ro)
            lo_ = min(e31.window_lo, float(fb.min()), float(fj.min()))
            hi_ = max(e31.window_hi, float(fb.max()), float(fj.max()))
            j_lo = max(int(np.searchsorted(log_e, np.log(lo_), side="left")) - 1, 1)
            j_hi = min(int(np.searchsorted(log_e, np.log(hi_), side="left")), len(log_e) - 2)
            win[(name, ro)] = (j_lo, j_hi, lo_, hi_)

    # ---------------- faults: positions drawn once per configuration -------------------------------
    frng = np.random.default_rng(np.random.SeedSequence([e83.seed_base, e83.branch_fault, ci_]))
    trials = {}
    for fname, fkind, size in FAULTS:
        if fkind == "column":
            continue
        n_tr = e83.n_trials
        trials[fname] = {"kind": fkind, "size": size, "aa": frng.integers(0, n_eval, n_tr),
                         "rows": frng.integers(0, R, n_tr),
                         "cols": frng.integers(0, K if fkind == "checksum_offset" else C, n_tr),
                         "br": frng.integers(0, 2, n_tr), "sg": np.where(frng.integers(0, 2, n_tr) == 0, 1.0, -1.0)}
    fault_ti = [t_grid.index(t) for t in e83.fault_t if t in t_grid]

    # ---------------- evaluation --------------------------------------------------------------
    rec = {}
    for name, kind in RULES:
        for ro in READOUTS:
            r_ = {"cnt": np.zeros((n_eval, T, K), np.int32), "any": np.zeros((n_eval, T), np.int32),
                  "s1": np.zeros((n_eval, T, K)), "s2": np.zeros((n_eval, T, K)), "pool": np.zeros((T, nb), np.int64)}
            for w in e83.window_n:
                r_[f"whist{w}"] = np.zeros((T, w + 1), np.int64)
            if name in CELL_RULES:
                j_lo, j_hi = win[(name, ro)][:2]
                nw = j_hi - j_lo + 2
                for hk in ("hb", "mb"):
                    r_[hk] = np.zeros((n_eval, T, nw), np.int32)
                    r_[hk + "_above"] = np.zeros((n_eval, T), np.int32)
            if kind == "cusum":
                r_["hcnt"] = np.zeros((n_eval, T, e83.n_h), np.int32)
                r_["hany"] = np.zeros((n_eval, T, e83.n_h), np.int32)
                r_["pool_h"] = np.zeros((T, len(hm)), np.int64)
                r_["grid_centre_equal"] = True
            rec[(name, ro)] = r_
    q_ev = np.empty((n_eval, K))
    P0_ev = np.empty((n_eval, K))
    det_rows, det_raw, matched, kstar, r2_dev = [], {}, {}, {}, []
    for ti, t in enumerate(t_grid):
        tct = time.perf_counter()
        keep = ti in fault_ti
        cur = {}
        cs_stream = {(nm, ro): np.empty((n_eval, K, N)) for nm in ("stale", "probe") for ro in READOUTS}
        for i, state, layout, X, Xs in arrays(False):
            d = array_at(state, layout, X, t, cfg)
            xbar = X.mean(axis=1, keepdims=True)
            if ti == 0:
                q_ev[i] = stream_rms(Xs, d["M"], layout)
                P0_ev[i] = d["P"]
            if keep:
                dev = {}
                for fname, tr in trials.items():
                    sel = np.flatnonzero(tr["aa"] == i)
                    rows = tr["rows"][sel]
                    if tr["kind"] == "device":
                        j = tr["cols"][sel]
                        pcol = np.where(tr["br"][sel] == 0, layout.pos_cols[j], layout.neg_cols[j])
                        g0, nu = state.g0[rows, pcol], state.nu[rows, pcol]
                    else:
                        g0 = nu = None
                    dev[fname] = (sel, g0, nu, X[:, rows].T.copy())
                cur[i] = {"r": d["r"].astype(np.float32), "yck": d["yck"].astype(np.float32), "P": d["P"],
                          "s": d["s"], "y0": d["y0"], "py0": d["py0"], "pyck0": d["pyck0"], "xbar": xbar[:, 0],
                          "dev": dev}
            for ro in READOUTS:
                sc = d["s"] if ro == "ratio" else 1.0
                z = sc * d["r"]
                zp = sc * (d["r"] - xbar * d["P"][None, :])
                cs_stream[("stale", ro)][i] = ((z - xbar * P0_ev[i][None, :]) / sig_p0).T
                cs_stream[("probe", ro)][i] = zp.T
                if keep:
                    cur[i][("msq", ro)] = (z * z).mean(axis=1)
                y1 = sc * d["yck"]
                stats = {}                          # per rule: the alarms, the thresholded statistic, its signed
                for b in e83.adc_bits:              # form (for the spreads) and the threshold
                    al = np.round(y1 / q_b[b]) != np.round((y1 - z) / q_b[b])
                    stats[f"exact{b}"] = (al, None, z / q_b[b], None)
                for s_ in e83.ewma_shifts:
                    ug, up = ewma_stats(z, s_, e83.ewma_passes)
                    stats[f"ewma_g{s_}"] = (None, np.abs(ug), ug, thr_of(f"ewma_g{s_}", ro, ti))
                    stats[f"ewma_p{s_}"] = (None, np.abs(up), up, thr_of(f"ewma_p{s_}", ro, ti))
                for name in ("const_t0", "const_eol", "const_age", "const_age_prev", "const_age_next", "band"):
                    stats[name] = (None, np.abs(z), z, thr_of(name, ro, ti))
                zg = z / q_ev[i][None, :]
                stats["band_g"] = (None, np.abs(zg), zg, thr_of("band_g", ro, ti))
                stats["band_g_add"] = (None, np.abs(zg), zg, thr_add(ro, ti, q_ev[i])[None, :])
                stats["probe"] = (None, np.abs(zp), zp, thr_of("probe", ro, ti))
                for name, kind in RULES:
                    if kind == "cusum":
                        continue
                    R_ = rec[(name, ro)]
                    al, st, sgn, thr = stats[name]
                    if al is None:
                        al = st > thr
                        zz = sgn / thr
                        if name == "band_g_add":
                            full = np.bincount(np.searchsorted(edges, (st / thr).ravel(), side="left"), minlength=nb)
                        else:
                            full = np.bincount(np.searchsorted(thr * edges, st.ravel(), side="left"), minlength=nb)
                        R_["pool"][ti] += full
                        if name in CELL_RULES:
                            j_lo, j_hi = win[(name, ro)][:2]
                            R_["hb"][i, ti], R_["hb_above"][i, ti] = full[j_lo:j_hi + 2], full[j_hi + 2:].sum()
                            fm = np.bincount(np.searchsorted(thr * edges, st.max(axis=1), side="left"),
                                             minlength=nb)
                            R_["mb"][i, ti], R_["mb_above"][i, ti] = fm[j_lo:j_hi + 2], fm[j_hi + 2:].sum()
                    else:
                        zz = sgn
                    R_["cnt"][i, ti] = al.sum(axis=0)
                    R_["any"][i, ti] = al.any(axis=1).sum()
                    R_["s1"][i, ti] = zz.sum(axis=0)
                    R_["s2"][i, ti] = (zz * zz).sum(axis=0)
                    for w in e83.window_n:
                        R_[f"whist{w}"][ti] += np.bincount(window_counts(al, w).ravel(), minlength=w + 1)
        # CUSUM on every evaluation array at once
        for ro in READOUTS:
            for name in CUSUM_RULES:
                kk = CUSUM_K[name]
                if name in ("cusum_t0", "cusum_band"):
                    x = cs_stream[("stale", ro)] / cusum_scale(name, ro, ti)
                else:
                    x = cs_stream[("probe", ro)] / (sig_p0 * cusum_scale(name, ro, ti))
                cnt, anyc, _, _ = cusum_counts(x, kval[kk], h_star[kk] * h_all)          # (H, A, K), (H, A)
                c1, a1, _, wn = cusum_counts(x, kval[kk], [h_star[kk]], windows=e83.window_n)
                R_ = rec[(name, ro)]
                R_["cnt"][:, ti] = c1[0]
                R_["any"][:, ti] = a1[0]
                R_["s1"][:, ti] = x.sum(axis=2)
                R_["s2"][:, ti] = (x * x).sum(axis=2)
                R_["hcnt"][:, ti] = cnt[i_f].sum(axis=2).T
                R_["hany"][:, ti] = anyc[i_f].T
                R_["pool_h"][ti] = cnt[i_m].sum(axis=(1, 2))
                R_["grid_centre_equal"] = R_["grid_centre_equal"] and \
                    bool(np.array_equal(cnt[i_1], c1[0]) and np.array_equal(anyc[i_1], a1[0]))
                for w in e83.window_n:
                    R_[f"whist{w}"][ti] += np.bincount(wn[w][0].ravel(), minlength=w + 1)
                # R2: the interpolated counts against a direct run at the extreme replicate thresholds
                hx = np.concatenate([hb_star[kk], hj_star[kk]])
                if np.isfinite(hx).all():
                    xs = x[:e83.r2_arrays]
                    direct = cusum_counts(xs, kval[kk], [hx.min(), hx.max()], want_any=False)[0]
                    grid = cnt[i_f][:, :e83.r2_arrays].sum(axis=2).T.astype(float)        # (r2_arrays, n_h)
                    for j_, hv in enumerate((hx.min(), hx.max())):
                        ip = interp_counts(grid, log_hf[kk], math.log(hv)).sum()
                        dv = float(direct[j_].sum())
                        r2_dev.append(abs(ip - dv) / max(dv, 1.0))
        del cs_stream
        # matched factors and window thresholds at this t (pooled fault-free evaluation ensemble)
        for name, kind in RULES:
            for ro in READOUTS:
                R_ = rec[(name, ro)]
                if kind == "exact":
                    matched[(name, ro, ti)] = None
                elif kind == "cusum":
                    lh = h_from_counts(R_["pool_h"][ti] / (n_eval * tot_c), log_hm[CUSUM_K[name]], e3.fpr0,
                                       log_rate=True)
                    matched[(name, ro, ti)] = None if lh is None else math.exp(lh) / h_star[CUSUM_K[name]]
                else:
                    pool = R_["pool"][ti]
                    cum_top = pool[::-1].cumsum()[::-1]
                    ok = cum_top[1] >= e3.fpr0 * pool.sum() >= cum_top[-1]
                    matched[(name, ro, ti)] = quantile_from_hist(pool, log_e, 1.0 - e3.fpr0) if ok else None
                for w in e83.window_n:
                    kstar[(name, ro, ti, w)] = kstar_window(R_[f"whist{w}"][ti], e83.window_alpha)
        if keep:
            det_rows += fault_detection(ti, t, conf, cur, trials, matched, kstar, thr_of, thr_add, cusum_scale,
                                        q_ev, P0_ev, h_star, kval, q_b, sig_p0, lam, N, K, cfg, e83, det_raw)
        del cur
        log.info("config %s, t/t0 %g done (%.1f s)", tag, t, time.perf_counter() - tct)

    # ---------------- rates, intervals, contrasts -------------------------------------------------
    den = {"fpr": tot_c, "alarm": float(N)}
    est, boot, jkc, jke, ok_exact, ok_win = {}, {}, {}, {}, True, True
    records = {"t_rel": np.asarray(t_grid), "w_cal": wc_all.astype(np.int16), "w_eval": we_all.astype(np.int16),
               "log_edges": log_e, "h_factors": hf, "h_matched_factors": hm, "FS": np.float64(FS),
               "q_group_eval": q_ev, "probe_t0_eval": P0_ev, "q_group_cal": q_cal}
    for kk in kval:
        records[f"h_star_{kk}"] = np.float64(h_star[kk])
        records[f"h_boot_{kk}"] = hb_star[kk]
        records[f"h_jk_{kk}"] = hj_star[kk]
        records[f"cusum_cal_counts_{kk}"] = ccal[kk].astype(np.int32)
    rows_f, cal_rows = [], []
    interval = {}
    for name, kind in RULES:
        for ro in READOUTS:
            R_ = rec[(name, ro)]
            key = (name, ro)
            interval[key] = "eval_only" if kind in ("exact", "band_g_add") else "two_stage"
            for met in METRICS:
                exact = (R_["cnt"].sum(axis=-1) if met == "fpr" else R_["any"]).astype(np.float64)
                k_ = (name, ro, met)
                est[k_] = exact.sum(0) / (n_eval * den[met])
                jke[k_] = (exact.sum(0) - exact) / ((n_eval - 1) * den[met])
                if interval[key] == "eval_only":
                    boot[k_] = np.einsum("bn,nt->bt", we_all, exact) / (we_all.sum(1)[:, None] * den[met])
                    jkc[k_] = None
                elif kind == "cusum":
                    kk = CUSUM_K[name]
                    cc = (R_["hcnt"] if met == "fpr" else R_["hany"]).astype(np.float64)
                    if not (np.array_equal(cc[:, :, e83.n_h // 2], exact) and R_["grid_centre_equal"]):
                        ok_exact = False
                    lh_b, lh_j = np.log(hb_star[kk]), np.log(hj_star[kk])
                    if (not np.isfinite(lh_b).all()) or (not np.isfinite(lh_j).all()) or \
                            min(lh_b.min(), lh_j.min()) < log_hf[kk][0] or max(lh_b.max(), lh_j.max()) > log_hf[kk][-1]:
                        ok_win = False
                        boot[k_] = np.full((e31.n_boot, T), np.nan)
                        jkc[k_] = np.full((n_cal, T), np.nan)
                    else:
                        cb = np.stack([interp_counts(cc, log_hf[kk], lh) for lh in lh_b])
                        boot[k_] = np.einsum("bn,bnt->bt", we_all, cb) / (we_all.sum(1)[:, None] * den[met])
                        cj = np.stack([interp_counts(cc, log_hf[kk], lh) for lh in lh_j])
                        jkc[k_] = cj.sum(axis=1) / (n_eval * den[met])
                else:
                    hk = "hb" if met == "fpr" else "mb"
                    j_lo, j_hi, lo_, hi_ = win[key]
                    k1 = mid + 1 - j_lo
                    ok_exact &= bool(np.array_equal(R_[hk + "_above"] + R_[hk][..., k1:].sum(axis=-1), exact))
                    ok_win &= bool(edges[j_lo - 1] < lo_ and hi_ <= edges[j_hi + 1])
                    ctw = window_top(R_[hk].astype(np.int64), R_[hk + "_above"].astype(np.int64))
                    fb, fj = factors(name, ro)
                    cb = above_cells(ctw, R_[hk], log_e, j_lo, fb)
                    boot[k_] = np.einsum("bn,bnt->bt", we_all, cb) / (we_all.sum(1)[:, None] * den[met])
                    cj = above_cells(ctw, R_[hk], log_e, j_lo, fj)
                    jkc[k_] = cj.sum(axis=1) / (n_eval * den[met])
                records[f"{name}__{ro}__{met}_boot"] = boot[k_]
                if jkc[k_] is not None:
                    records[f"{name}__{ro}__{met}_jk_cal"] = jkc[k_]
            for k2, v2 in R_.items():
                if isinstance(v2, np.ndarray):
                    records[f"{name}__{ro}__{k2}"] = v2
            for ti, t in enumerate(t_grid):
                if kind == "exact":
                    thr_v = q_b[int(name[5:])]
                elif kind == "cusum":
                    thr_v = h_star[CUSUM_K[name]]
                elif kind == "band_g_add":
                    thr_v = float("nan")
                else:
                    thr_v = thr_of(name, ro, ti)
                row = {"encoding": "b", "sigma_nu": sig, "eval_first": off, "m": m, "c": c, "rule": name,
                       "kind": kind, "readout": ro, "t_rel": t, "n_cal": n_cal, "n_eval": n_eval,
                       "threshold": float(thr_v), "interval": interval[key],
                       "matched_factor": matched[(name, ro, ti)] if matched[(name, ro, ti)] is not None else ""}
                if kind == "cusum":
                    row["cusum_k"] = kval[CUSUM_K[name]]
                    row["scale_factor"] = float(cusum_scale(name, ro, ti))
                for w in e83.window_n:
                    kw, gw, fw = kstar[(name, ro, ti, w)]
                    row[f"kstar_{w}"], row[f"gamma_{w}"], row[f"window_share_at_kstar_{w}"] = kw, gw, fw
                for met in METRICS:
                    k_ = (name, ro, met)
                    bb = boot[k_][:, ti]
                    jj = [jke[k_][:, ti]] if jkc[k_] is None else [jkc[k_][:, ti], jke[k_][:, ti]]
                    if np.isfinite(bb).all():
                        lo, hi = bca_interval(bb, est[k_][ti], jj, e31.ci_level)
                        plo, phi = percentile_interval(bb, e31.ci_level)
                    else:
                        lo = hi = plo = phi = float("nan")
                    row[met], row[met + "_lo"], row[met + "_hi"] = float(est[k_][ti]), lo, hi
                    row[met + "_pct_lo"], row[met + "_pct_hi"] = plo, phi
                row.update(spreads(R_["cnt"][:, ti, :], R_["s1"][:, ti, :], R_["s2"][:, ti, :], R_["any"][:, ti], N))
                rows_f.append(row)
    rows_c = []
    for ro in READOUTS:
        for name, kind in RULES:
            if name == "band":
                continue
            for met in METRICS:
                A_, B_ = (name, ro, met), ("band", ro, met)
                for ti, t in enumerate(t_grid):
                    dlt = float(est[A_][ti] - est[B_][ti])
                    bd = boot[A_][:, ti] - boot[B_][:, ti]
                    if not np.isfinite(bd).all():
                        continue
                    jA = jkc[A_][:, ti] if jkc[A_] is not None else np.zeros(n_cal)
                    jj = [jA - jkc[B_][:, ti], jke[A_][:, ti] - jke[B_][:, ti]]
                    lo, hi = bca_interval(bd, dlt, jj, e31.ci_level)
                    rows_c.append({"sigma_nu": sig, "eval_first": off, "readout": ro, "rule": name, "base": "band",
                                   "metric": met, "t_rel": t, "a": float(est[A_][ti]), "b": float(est[B_][ti]),
                                   "diff": dlt, "diff_lo": lo, "diff_hi": hi, "p_bca": bca_p(bd, dlt, jj),
                                   "interval": "two_stage" if interval[(name, ro)] == "two_stage"
                                   else "eval_only_for_" + name})
    det_c = detection_contrasts(det_raw, we_all, n_eval, e31, conf, e83)
    for cl in theta:
        lo_p, hi_p = percentile_interval(fac[cl], e31.ci_level)
        cal_rows.append({"sigma_nu": sig, "eval_first": off, "class": cl, "readout": "both", "t_rel": 1.0,
                         "value": theta[cl], "ci_lo": theta[cl] * lo_p, "ci_hi": theta[cl] * hi_p})
        records[f"class_{cl}__hcal"] = hcal[cl]
    for ro in READOUTS:
        for ti, t in enumerate(t_grid):
            lo_p, hi_p = percentile_interval(fac[("t", ro)][:, ti], e31.ci_level)
            cal_rows.append({"sigma_nu": sig, "eval_first": off, "class": "age_table", "readout": ro, "t_rel": t,
                             "value": float(theta_t[ro][ti]), "ci_lo": float(theta_t[ro][ti] * lo_p),
                             "ci_hi": float(theta_t[ro][ti] * hi_p)})
        records[f"age_table__{ro}__hcal"] = hcal_t[ro]
        records[f"age_table__{ro}__value"] = theta_t[ro]
    for kk in kval:
        hb = hb_star[kk]
        lo_p, hi_p = percentile_interval(hb, e31.ci_level) if np.isfinite(hb).all() else (np.nan, np.nan)
        cal_rows.append({"sigma_nu": sig, "eval_first": off, "class": f"cusum_h_k{kval[kk]:g}", "readout": "both",
                         "t_rel": 1.0, "value": h_star[kk], "ci_lo": lo_p, "ci_hi": hi_p})
    for b in e83.adc_bits:
        cal_rows.append({"sigma_nu": sig, "eval_first": off, "class": f"adc_lsb_{b}", "readout": "both",
                         "t_rel": 1.0, "value": q_b[b], "ci_lo": "", "ci_hi": ""})
    for k_, v_ in det_raw.items():
        records["det__" + "__".join(str(x) for x in k_)] = v_
    # internal identities at t0: const_t0, const_age and band; band_g and band_g_add; the CUSUM rules with k
    ident = True
    for ro in READOUTS:
        for grp in (("const_t0", "const_age", "band"), ("band_g", "band_g_add"),
                    ("cusum_t0", "cusum_band", "cusum_probe")):
            a0 = rec[(grp[0], ro)]
            for g_ in grp[1:]:
                ident &= bool(np.array_equal(rec[(g_, ro)]["cnt"][:, 0], a0["cnt"][:, 0]) and
                              np.array_equal(rec[(g_, ro)]["any"][:, 0], a0["any"][:, 0]))
    r2_max = float(max(r2_dev)) if r2_dev else float("nan")
    worst = {}
    for r in rows_f:
        kk_ = (r["rule"], r["readout"])
        worst[kk_] = max(worst.get(kk_, 0.0), r["fpr_hi"] if np.isfinite(r["fpr_hi"]) else np.inf)
    log.info("config %s: largest upper bound of the false-alarm rate: %s; cells exact %s, factors inside the stored "
             "cells %s; identities at t0 %s; CUSUM grid against direct runs: largest relative difference %.4f; "
             "%.1f s", tag, ", ".join(f"{k_[0]}/{k_[1]} {v_:.4f}" for k_, v_ in worst.items()), ok_exact, ok_win,
             ident, r2_max, time.perf_counter() - tc0)
    ok = {"exact": ok_exact, "window": ok_win, "identities": ident,
          "cusum_grid": bool(np.isfinite(r2_max) and r2_max <= e83.r2_tol), "cusum_grid_max": r2_max}
    return rows_f, rows_c, det_rows, det_c, cal_rows, records, ok


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------

def fault_detection(ti, t, conf, cur, trials, matched, kstar, thr_of, thr_add, cusum_scale, q_ev, P0_ev, h_star,
                    kval, q_b, sig_p0, lam, N, K, cfg, e83, det_raw, chunk=500):
    """Detection at one time point, in chunks of trials. Every fault is persistent and present in the whole
    stream of its group; it appears after the reads made at deployment (P0, q_g). States: static (rules
    without a reference or estimator), onset (the probe of the time point, or the estimator, from before the
    fault; the CUSUM starts at 0 with the fault present) and steady (the probe read with the fault; the EWMA
    estimator fed by the faulty stream)."""
    L = math.log(t)
    acc = {}

    def cases():
        for fname, tr in trials.items():
            n_tr = len(tr["aa"])
            gi_all = tr["cols"] if tr["kind"] == "checksum_offset" else tr["cols"] // e83.m
            delta = np.zeros(n_tr)                    # change of the logical matrix entry of the faulty device
            xi = np.empty((n_tr, N))
            small = np.zeros(n_tr, bool) if tr["kind"] == "device" else None
            floored = np.zeros(n_tr, bool) if tr["kind"] == "device" else None
            for i, ca in cur.items():
                sel, g0, nu, xr = ca["dev"][fname]
                if sel.size == 0:
                    continue
                bsign = np.where(tr["br"][sel] == 0, 1.0, -1.0)
                if tr["kind"] == "device":
                    g_new = np.maximum(g0 + tr["sg"][sel] * tr["size"], cfg.g0_floor)
                    delta[sel] = bsign * (g_new - g0) * np.exp(-nu * L)
                    small[sel] = np.abs(g_new - g0) < 0.05
                    floored[sel] = g0 + tr["sg"][sel] * tr["size"] < cfg.g0_floor
                else:
                    delta[sel] = bsign * tr["sg"][sel] * tr["size"]
                xi[sel] = xr
            wgt = 1.0 if tr["kind"] == "checksum_offset" else -lam
            for c0 in range(0, n_tr, chunk):
                idx = np.arange(c0, min(c0 + chunk, n_tr))
                arr_of = tr["aa"][idx]
                gi = gi_all[idx]
                r_g = np.stack([cur[int(a)]["r"][:, g].astype(np.float64) for a, g in zip(arr_of, gi)])
                r1 = r_g + wgt * xi[idx] * delta[idx, None]
                ph = np.array([cur[int(a)]["P"][g] for a, g in zip(arr_of, gi)])
                yck = np.stack([cur[int(a)]["yck"][:, g].astype(np.float64) for a, g in zip(arr_of, gi)])
                yck_f = yck + xi[idx] * delta[idx, None] if tr["kind"] == "checksum_offset" else yck
                yield (fname, arr_of, gi, r_g, r1, ph, ph + wgt * delta[idx], yck, yck_f,
                       None if small is None else (small[idx], floored[idx]))
        aa = np.array(sorted(cur))
        gi = np.zeros(len(aa), int)
        r_g = np.stack([cur[int(a)]["r"][:, 0].astype(np.float64) for a in aa])
        yck = np.stack([cur[int(a)]["yck"][:, 0].astype(np.float64) for a in aa])
        ph = np.array([cur[int(a)]["P"][0] for a in aa])
        pyck = np.array([cur[int(a)]["pyck0"] for a in aa])
        y0 = np.stack([cur[int(a)]["y0"] for a in aa])
        py0 = np.array([cur[int(a)]["py0"] for a in aa])
        yield ("checksum_column_open", aa, gi, r_g, r_g - yck, ph, ph - pyck, yck, np.zeros_like(yck), None)
        yield ("data_column_open", aa, gi, r_g, r_g + lam * y0, ph, ph + lam * py0, yck, yck, None)

    def put(key, fields):
        a_ = acc.setdefault(key, {k: [] for k in fields})
        for k, v in fields.items():
            a_[k].append(v)

    def alarms_of(x):
        """(rate, first, window counts per w) from an alarm array (n, N) or from CUSUM outputs."""
        if isinstance(x, tuple):
            cnt, first, wn = x
            return cnt / N, first, wn
        first = np.where(x.any(axis=1), x.argmax(axis=1), N)
        return x.sum(axis=1) / N, first, {w: window_counts(x[..., None], w)[..., 0] for w in e83.window_n}

    for fname, arr_of, gi, r_g, r1, ph, p1, yck_h, yck_f, small in cases():
        n = len(arr_of)
        s_a = np.array([cur[int(a)]["s"] for a in arr_of])
        xbar = np.stack([cur[int(a)]["xbar"] for a in arr_of])
        P0 = P0_ev[arr_of, gi]
        qg = q_ev[arr_of, gi]
        for ro in READOUTS:
            sc = s_a if ro == "ratio" else np.ones(n)
            msq = np.stack([cur[int(a)][("msq", ro)] for a in arr_of])
            z_h = sc[:, None] * r_g
            z_f = sc[:, None] * r1
            zp_h = sc[:, None] * (r_g - xbar * ph[:, None])
            zp_on = sc[:, None] * (r1 - xbar * ph[:, None])
            zp_st = sc[:, None] * (r1 - xbar * p1[:, None])
            v_h = (z_h - xbar * P0[:, None]) / sig_p0
            v_f = (z_f - xbar * P0[:, None]) / sig_p0
            y1_h = sc[:, None] * yck_h
            y1_f = sc[:, None] * yck_f
            st = {}

            def thr_pair(name, uf, uh, thr):
                mf = matched[(name, ro, ti)]
                return (uf > thr, uh > thr, None if mf is None else uf > mf * thr,
                        None if mf is None else uh > mf * thr)

            for b in e83.adc_bits:
                q = q_b[b]
                st[(f"exact{b}", "static")] = (np.round(y1_f / q) != np.round((y1_f - z_f) / q),
                                               np.round(y1_h / q) != np.round((y1_h - z_h) / q), None, None)
            for name in ("const_t0", "const_eol", "const_age", "const_age_prev", "const_age_next", "band"):
                st[(name, "static")] = thr_pair(name, np.abs(z_f), np.abs(z_h), thr_of(name, ro, ti))
            st[("band_g", "static")] = thr_pair("band_g", np.abs(z_f) / qg[:, None], np.abs(z_h) / qg[:, None],
                                                thr_of("band_g", ro, ti))
            st[("band_g_add", "static")] = thr_pair("band_g_add", np.abs(z_f) / qg[:, None], np.abs(z_h) / qg[:, None],
                                                    thr_add(ro, ti, qg)[:, None])
            thr = thr_of("probe", ro, ti)
            st[("probe", "onset")] = thr_pair("probe", np.abs(zp_on), np.abs(zp_h), thr)
            st[("probe", "steady")] = thr_pair("probe", np.abs(zp_st), np.abs(zp_h), thr)
            for s__ in e83.ewma_shifts:
                vg_h = ewma_prev(z_h * z_h, s__, e83.ewma_passes)
                vp_h = ewma_prev(msq, s__, e83.ewma_passes)
                msq_f = msq + (z_f * z_f - z_h * z_h) / K
                for nm, vh, xf in ((f"ewma_g{s__}", vg_h, z_f * z_f), (f"ewma_p{s__}", vp_h, msq_f)):
                    thr = thr_of(nm, ro, ti)
                    uh = np.abs(z_h) / np.sqrt(vh)
                    u_st = np.abs(z_f) / np.sqrt(ewma_prev(xf, s__, e83.ewma_passes))
                    u_on = np.abs(z_f) / np.sqrt(ewma_from(xf, s__, vh[:, :1]))
                    st[(nm, "steady")] = thr_pair(nm, u_st, uh, thr)
                    st[(nm, "onset")] = thr_pair(nm, u_on, uh, thr)
            for name in CUSUM_RULES:
                kk = CUSUM_K[name]
                bt = cusum_scale(name, ro, ti)
                mf = matched[(name, ro, ti)]
                hs = [h_star[kk]] + ([h_star[kk] * mf] if mf is not None else [])
                if name in ("cusum_t0", "cusum_band"):
                    pairs = (("onset", v_f / bt),)
                    xh = v_h / bt
                else:
                    pairs = (("onset", zp_on / (sig_p0 * bt)), ("steady", zp_st / (sig_p0 * bt)))
                    xh = zp_h / (sig_p0 * bt)
                ch, _, fh, wh = cusum_counts(xh, kval[kk], hs, want_any=False, want_first=True, windows=e83.window_n)
                for st_, xf in pairs:
                    cf, _, ff, wf = cusum_counts(xf, kval[kk], hs, want_any=False, want_first=True,
                                                 windows=e83.window_n)
                    st[(name, st_)] = ((cf[0], ff[0], {w: wf[w][0] for w in wf}),
                                       (ch[0], fh[0], {w: wh[w][0] for w in wh}),
                                       None if mf is None else (cf[1], ff[1], {w: wf[w][1] for w in wf}),
                                       None if mf is None else (ch[1], fh[1], {w: wh[w][1] for w in wh}))
            for (name, st_), (af, ah, amf, amh) in st.items():
                f = {"arr": np.asarray(arr_of, np.int32)}
                f["pf"], f["ff"], wf = alarms_of(af)
                f["ph"], f["fh"], wh = alarms_of(ah)
                for w in e83.window_n:
                    f[f"wf{w}"] = window_power(wf[w], kstar[(name, ro, ti, w)])
                    f[f"wh{w}"] = window_power(wh[w], kstar[(name, ro, ti, w)])
                if amf is not None:
                    f["pmf"] = alarms_of(amf)[0]
                    f["pmh"] = alarms_of(amh)[0]
                if small is not None:
                    f["small"] = small[0].astype(float)
                    f["floored"] = small[1].astype(float)
                put((fname, ro, name, st_, f"{t:g}"), f)
    rows = []
    sig, off = conf
    for key, a_ in acc.items():
        v = {k: np.concatenate(x) for k, x in a_.items()}
        for k in v:
            det_raw[key + (k,)] = v[k].astype(np.int32) if k in ("ff", "fh", "arr") else v[k]
        row = {"sigma_nu": sig, "eval_first": off, "fault": key[0], "readout": key[1], "rule": key[2],
               "state": key[3], "t_rel": t, "n_trials": len(v["pf"]), "detection": float(v["pf"].mean()),
               "fpr_pair": float(v["ph"].mean()), "excess": float((v["pf"] - v["ph"]).mean()),
               "interval": "eval_only_thresholds_fixed"}
        lat = key[3] != "steady"
        for n_ in e83.latency_n:
            row[f"first_within_{n_}"] = float((v["ff"] < n_).mean()) if lat else ""
            row[f"first_within_{n_}_fault_free"] = float((v["fh"] < n_).mean()) if lat else ""
        for w in e83.window_n:
            row[f"window_power_{w}"] = float(v[f"wf{w}"].mean())
            row[f"window_fpr_pair_{w}"] = float(v[f"wh{w}"].mean())
            row[f"kstar_{w}"], row[f"gamma_{w}"] = kstar[(key[2], key[1], ti, w)][:2]
        if "pmf" in v and len(v["pmf"]) == len(v["pf"]):
            row["detection_matched"], row["fpr_pair_matched"] = float(v["pmf"].mean()), float(v["pmh"].mean())
        else:
            row["detection_matched"] = row["fpr_pair_matched"] = ""
        row["share_change_below_0.05"] = float(v["small"].mean()) if "small" in v else ""
        row["share_floored"] = float(v["floored"].mean()) if "floored" in v else ""
        rows.append(row)
    return rows


def array_ratio(arr, vals, we_all, n_eval):
    """Per-trial values aggregated per array: the estimate, the replicate estimates (stage-2 weights) and the
    leave-one-array-out estimates of the arrays with trials."""
    cnt = np.bincount(arr, minlength=n_eval).astype(np.float64)
    sv = np.bincount(arr, weights=vals, minlength=n_eval)
    est = float(sv.sum() / cnt.sum())
    bt = (we_all @ sv) / (we_all @ cnt)
    jk = ((sv.sum() - sv) / np.maximum(cnt.sum() - cnt, 1.0))[cnt > 0]
    return est, bt, jk


def excess_counts(det_raw, k, base, N):
    """Per-trial paired excess of rule-state k minus the band's on the same trials, in alarm counts: integers, so
    that a difference that is 0 is exactly 0."""
    def c(key, f):
        return np.rint(det_raw[key + (f,)] * N)
    return (c(k, "pf") - c(k, "ph")) - (c(base, "pf") - c(base, "ph"))


def detection_contrasts(det_raw, we_all, n_eval, e31, conf, e83):
    """Per fault, rule, readout, state and t: the detection rate, the paired excess and the window power at
    n = 10 and 100 with percentile intervals over arrays (thresholds fixed), and the paired excess of the rule
    minus the band's on the same trials (BCa, evaluation jackknife)."""
    sig, off = conf
    out = []
    keys = sorted({k[:5] for k in det_raw})
    for k in keys:
        arr = det_raw[k + ("arr",)]
        pf, ph = det_raw[k + ("pf",)], det_raw[k + ("ph",)]
        row = {"sigma_nu": sig, "eval_first": off, "fault": k[0], "readout": k[1], "rule": k[2], "state": k[3],
               "t_rel": float(k[4]), "interval": "eval_only_thresholds_fixed"}
        for nm, vals in (("detection", pf), ("excess", pf - ph)) + tuple(
                (f"window_power_{w}", det_raw[k + (f"wf{w}",)]) for w in e83.window_n):
            e_, bt, _ = array_ratio(arr, vals, we_all, n_eval)
            row[nm] = e_
            row[nm + "_lo"], row[nm + "_hi"] = percentile_interval(bt, e31.ci_level)
        base = (k[0], k[1], "band", "static", k[4])
        if k[2] != "band" and base + ("pf",) in det_raw:
            e_, bt, jk = array_ratio(arr, excess_counts(det_raw, k, base, e31.n_mvm), we_all, n_eval)
            e_, bt, jk = e_ / e31.n_mvm, bt / e31.n_mvm, jk / e31.n_mvm
            lo, hi = bca_interval(bt, e_, [jk], e31.ci_level)
            row.update({"excess_minus_band": e_, "excess_minus_band_lo": lo, "excess_minus_band_hi": hi,
                        "p_bca": bca_p(bt, e_, [jk])})
        out.append(row)
    return out


def det_contrast(det_raw, ka, kb, metric, we_all, n_eval, e31):
    """A detection metric of rule-state ka minus kb on the same trials, BCa with the evaluation jackknife."""
    def val(k):
        if metric == "excess":
            return det_raw[k + ("pf",)] - det_raw[k + ("ph",)]
        return det_raw[k + (metric,)]
    arr = det_raw[ka + ("arr",)]
    e_, bt, jk = array_ratio(arr, val(ka) - val(kb), we_all, n_eval)
    lo, hi = bca_interval(bt, e_, [jk], e31.ci_level)
    return e_, lo, hi, bca_p(bt, e_, [jk])


# ---------------------------------------------------------------------------
# reproduction, primary claims, files
# ---------------------------------------------------------------------------

def reproduce(run_dir, confs, e83, log):
    """R0: band and probe of both readouts equal E3.2's counts (evaluation arrays 0 ... 499), and the band with
    the ratio readout E3.1's counts of the main configuration (evaluation arrays 500 ... 999)."""
    n_ok, ok, miss = 0, True, []
    for conf in confs:
        sig, off = conf
        mine = np.load(run_dir / "records" / f"{tag_of(conf)}.npz")
        n0 = mine["band__ratio__cnt"].shape[0]
        if off == 0:
            f = ROOT / "results" / "E3.2" / e83.r0_e32_run / "records" / f"b_s{sig:g}_m16_c1_ratio.npz"
            if not f.exists():
                miss.append(tag_of(conf))
                continue
            ref = np.load(f)
            for rule, ro, rref in (("band", "ratio", "band_ratio"), ("band", "direct", "band_direct"),
                                   ("probe", "ratio", "probe_ratio"), ("probe", "direct", "probe_direct")):
                same = np.array_equal(mine[f"{rule}__{ro}__cnt"], ref[f"{rref}__cnt"][:n0]) and \
                    np.array_equal(mine[f"{rule}__{ro}__any"], ref[f"{rref}__any"][:n0])
                ok &= bool(same)
                n_ok += 1
                log.info("R0 %s %s/%s against E3.2 %s: %s", tag_of(conf), rule, ro, rref, "equal" if same else "DIFFERS")
        else:
            f = ROOT / "results" / "E3.1" / e83.r0_e31_run / "counts" / f"b_s{sig:g}_m16_c1_ratio.npz"
            if not f.exists():
                miss.append(tag_of(conf))
                continue
            ref = np.load(f)
            same = np.array_equal(mine["band__ratio__cnt"], ref["cnt"][off:off + n0]) and \
                np.array_equal(mine["band__ratio__any"], ref["anyc"][off:off + n0])
            ok &= bool(same)
            n_ok += 1
            log.info("R0 %s band/ratio against E3.1 (arrays %d ... %d): %s", tag_of(conf), off, off + n0 - 1,
                     "equal" if same else "DIFFERS")
    return n_ok, ok, miss


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - r) * pvals[i]))
        adj[i] = run
    return adj


def primary_rows(rows_c, prim_det):
    """P1 cusum_probe minus probe (onset), randomized window power at n = 10, data offset 0.3, t0 (the readouts
    coincide at t0); per readout P2 cusum_probe, P3 band_g_add and P4 const_age minus the band, false-alarm rate
    at 10^8 t0; on the configuration with the unseen evaluation arrays; Holm over the seven."""
    out = []
    if ("P1", "direct") in prim_det:                     # at t0 both readouts give the same statistics
        e_, lo, hi, p_ = prim_det[("P1", "direct")]
        out.append({"claim": "P1", "readout": "both (equal at t0)", "rule": "cusum_probe (onset) minus probe (onset)",
                    "quantity": "window power at n = 10, data_offset_0.3", "t_rel": 1.0, "diff": e_,
                    "diff_lo": lo, "diff_hi": hi, "p_bca": p_, "interval": "eval_only_thresholds_fixed"})
    for ro in READOUTS:
        for lab, rule in (("P2", "cusum_probe"), ("P3", "band_g_add"), ("P4", "const_age")):
            r = [x for x in rows_c if x["readout"] == ro and x["rule"] == rule and x["metric"] == "fpr"
                 and x["t_rel"] == 1e8]
            if r:
                out.append({"claim": lab, "readout": ro, "rule": f"{rule} minus band", "quantity": "false-alarm rate",
                            "t_rel": 1e8, "diff": r[0]["diff"], "diff_lo": r[0]["diff_lo"],
                            "diff_hi": r[0]["diff_hi"], "p_bca": r[0]["p_bca"], "interval": r[0]["interval"]})
    if out:
        adj = holm(np.array([r["p_bca"] for r in out]))
        for r, a in zip(out, adj):
            r["p_holm"] = float(a)
    return out


def file_hashes(paths):
    return {Path(p).relative_to(ROOT).as_posix():
            hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None for p in paths}


def write_csv(path, rows):
    fields = []
    for r in rows:
        for k_ in r:
            if k_ not in fields:
                fields.append(k_)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E8.3")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()

    cfg, e3, e31, e32, e83 = E1Config(), E3Config(), E31Config(), E32Config(), E83Config()
    p = physics_params(cfg)
    t_grid = list(e3.t_rel_grid)
    confs = list(CONFIGURATIONS)
    prim_ci = e83.primary_configuration
    if args.smoke:
        t_grid = [1.0, 10.0, 1e2, 1e4, 1e8]
        e31 = dataclasses.replace(e31, n_mvm=300, n_boot=200)
        e32 = dataclasses.replace(e32, n_ref_mc=20_000)
        e83 = dataclasses.replace(e83, n_cal=20, n_eval=12, n_trials=200, fault_t=(1.0, 1e4), r2_arrays=12)
        confs = [(0.02, 0), (0.02, 12)]
        prim_ci = 1
    inputs = [ROOT / "experiments" / n for n in (
        "E8.3/E8_3_rule_comparison.py", "E8.3/E8_3_config.py", "E8.3/E8_3_protocol.md", "E8.3/independent/e83_check.py",
        "E3.2/E3_2_ratio_robustness.py", "E3.2/E3_2_config.py", "E3.1/E3_1_backtest_scale.py",
        "E3.1/E3_1_config.py", "E3/E3_config.py",
        "E3/E3_validity_domain_scan.py", "E1/E1_config.py", "E9/E9_measured_statistics.py", "E9/E9_config.py",
        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E10/E10_detection_bound.py", "E10/E10_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E8.3: input files missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = {"e31": json.loads(json.dumps(dataclasses.asdict(e31))), "e32": json.loads(json.dumps(dataclasses.asdict(e32))),
            "e83": json.loads(json.dumps(dataclasses.asdict(e83))), "t_grid": t_grid,
            "configurations": json.loads(json.dumps(confs)), "rules": json.loads(json.dumps(RULES)),
            "faults": json.loads(json.dumps(FAULTS)), "smoke": args.smoke}
    prev = None
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        log = io_utils.get_logger("E8.3", ROOT / "logs" / "E8.3" / f"E8.3_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            diff = [k_ for k_ in h0 if prev["input_sha256"].get(k_) != h0[k_]]
            log.info("E8.3 run %s: resume refused; differs from config.json: %s", runstamp,
                     ", ".join((["plan"] if prev["plan"] != plan else []) + diff))
            return 1
        log.info("E8.3 run %s resumed", runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp="E8.3", suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger("E8.3", paths.logs / f"E8.3_{runstamp}.log")
        log.info("E8.3 run %s starting (smoke=%s, %d configurations, %d rules, %d readouts, %d faults)", runstamp,
                 args.smoke, len(confs), len(RULES), len(READOUTS), len(FAULTS))
        snap = io_utils.config_snapshot(e83, vars(args), {"runstamp": runstamp, "plan": plan,
                                                          "pcm_drift_version": pcm_drift.__version__,
                                                          "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t_start = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "records").mkdir(exist_ok=True)
    for ci_, conf in enumerate(confs):
        tag = tag_of(conf)
        part = run_dir / "partial" / f"{tag}.json"
        if part.exists():
            log.info("config %s: kept from an earlier segment", tag)
            continue
        rows_f, rows_c, det_rows, det_c, cal_rows, records, ok = run_configuration(
            ci_, conf, cfg, e3, e31, e32, e83, p, t_grid, log)
        prim = {}
        if ci_ == prim_ci:
            w_ev = records["w_eval"].astype(np.float64)
            dr = {tuple(k_[5:].split("__")): v_ for k_, v_ in records.items() if k_.startswith("det__")}
            ka = ("data_offset_0.3", "direct", "cusum_probe", "onset", "1")
            kb = ("data_offset_0.3", "direct", "probe", "onset", "1")
            if ka + ("wf10",) in dr:
                prim[("P1", "direct")] = det_contrast(dr, ka, kb, "wf10", w_ev, e83.n_eval, e31)
        tmp_npz = run_dir / "records" / f"{tag}.tmp.npz"
        np.savez_compressed(tmp_npz, **records)
        tmp_npz.replace(run_dir / "records" / f"{tag}.npz")
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fpr": rows_f, "contrasts": rows_c, "detection": det_rows, "det_contrasts": det_c,
                                   "cal": cal_rows, "ok": ok,
                                   "primary_det": {f"{k_[0]}|{k_[1]}": v_ for k_, v_ in prim.items()}}),
                       encoding="utf-8")
        tmp.replace(part)

    agg = {k_: [] for k_ in ("fpr", "contrasts", "detection", "det_contrasts", "cal")}
    oks, prim_c, prim_det = [], [], {}
    for ci_, conf in enumerate(confs):
        d = json.loads((run_dir / "partial" / f"{tag_of(conf)}.json").read_text(encoding="utf-8"))
        for k_ in agg:
            agg[k_] += d[k_]
        oks.append(d["ok"])
        if ci_ == prim_ci:
            prim_c = d["contrasts"]
            prim_det = {tuple(k_.split("|")): tuple(v_) for k_, v_ in d["primary_det"].items()}
    prim = primary_rows(prim_c, prim_det)
    ok_prim = len(prim) == 7 and all(np.isfinite(r["p_bca"]) and np.isfinite(r["diff"]) for r in prim)
    for name in ("fpr", "contrasts", "detection", "det_contrasts"):
        write_csv(run_dir / f"{name}.csv", agg[name])
    write_csv(run_dir / "calibration.csv", agg["cal"])
    write_csv(run_dir / "primary.csv", prim)
    log.info("written: fpr.csv (%d rows), contrasts.csv (%d), detection.csv (%d), det_contrasts.csv (%d), "
             "calibration.csv (%d), primary.csv (%d)", len(agg["fpr"]), len(agg["contrasts"]), len(agg["detection"]),
             len(agg["det_contrasts"]), len(agg["cal"]), len(prim))
    by = {}
    for r in agg["fpr"]:
        by.setdefault((r["rule"], r["readout"]), {}).setdefault((r["sigma_nu"], r["eval_first"]), []).append(r)
    for (name, ro), per in by.items():
        ok_s = [s_ for s_, rs in per.items() if max(x["fpr_hi"] for x in rs) <= e31.fpr_budget_ucb]
        last = {s_: [x for x in rs if x["t_rel"] == t_grid[-1]][0]["fpr"] for s_, rs in per.items()}
        log.info("budget criterion, %s / %s (largest upper bound over t <= %.3f, %s): %s; rate at the last time "
                 "point %s", name, ro, e31.fpr_budget_ucb, per[next(iter(per))][0]["interval"],
                 ", ".join(f"{s_[0]:g}/{s_[1]}" for s_ in ok_s) or "none",
                 ", ".join(f"{s_[0]:g}/{s_[1]}: {v_:.4f}" for s_, v_ in last.items()))
    for r in prim:
        log.info("primary claim %s, %s, %s, t/t0 %g: %s %+.5f [%+.5f, %+.5f], p %.4f, Holm %.4f (%s)", r["claim"],
                 r["readout"], r["rule"], r["t_rel"], r["quantity"], r["diff"], r["diff_lo"], r["diff_hi"], r["p_bca"],
                 r["p_holm"], r["interval"])
    log.info("primary claims: %d of 7 present with finite values: %s", len(prim), "PASS" if ok_prim else "FAIL")
    ok_exact = all(o["exact"] for o in oks)
    ok_win = all(o["window"] for o in oks)
    ok_grid = all(o["cusum_grid"] for o in oks)
    ok_id = all(o["identities"] for o in oks)
    log.info("R2 stored cells exact at every rule's threshold, every replicate threshold inside the cells and the h "
             "grid, the interpolated CUSUM counts within %.2f of direct runs (largest %.4f): %s", e83.r2_tol,
             max(o["cusum_grid_max"] for o in oks), "PASS" if (ok_exact and ok_win and ok_grid) else "FAIL")
    log.info("R0 identities at t0 (const_t0 = const_age = band, band_g = band_g_add, the CUSUM rules with k = %g): %s",
             e83.cusum_k, "PASS" if ok_id else "FAIL")
    ok_r0 = ok_id
    if args.smoke:
        log.info("R0 reproduction of E3.2 and E3.1: not applicable to a smoke run")
    else:
        n_r0, ok_rep, miss = reproduce(run_dir, confs, e83, log)
        if miss:
            log.info("R0 reproduction: NOT RUN for %s (records not found)", ", ".join(miss))
        log.info("R0 reproduction of E3.2 and E3.1 (%d comparisons): %s", n_r0,
                 ("PASS" if ok_rep else "FAIL") if n_r0 else "NOT RUN")
        ok_r0 &= ok_rep and n_r0 > 0 and not miss
    h1 = file_hashes(inputs)
    ok_in = h1 == (h0 if prev is None else prev["input_sha256"])
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E8.3 run %s complete in %.1f s; every number above traces to %s", runstamp,
             time.perf_counter() - t_start, run_dir)
    return 0 if (ok_exact and ok_win and ok_grid and ok_in and ok_r0 and ok_prim) else 1


if __name__ == "__main__":
    sys.exit(main())
