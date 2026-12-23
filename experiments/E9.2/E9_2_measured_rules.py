#!/usr/bin/env python3
"""E9.2: the decision rules of E8.3 under the measured statistics, on the arrays, read draws and
faults of E11.

E8.3 compares constant tolerances from an age table, the band, the probe, EWMA and CUSUM rules
on the arrays of the provisional model, which has no read noise. Here the same rules run on the
arrays of the main measured model of E9 and E11 (hermes1), with both of E11's read-noise
treatments (one read state per time point; a new read for every inference and for the probe)
and both readouts (the check after and before the ratio scaling):
  - calibration on E11's 500 calibration arrays: the t0 thresholds, the age table at every
    time point, the EWMA thresholds and the CUSUM thresholds h of three reference values;
  - false-alarm and array alarm rates with two-stage intervals, contrasts against the band;
  - detection of E11's four faults (column opens and stuck devices of group 0) and of device
    offsets on data and checksum columns: per inference, at a matched false-alarm rate, with
    latencies, and at the group level with the randomized count rule on windows;
  - an evaluation ensemble that no run has used, for the primary claims.

Run from the project root:

    python experiments/E9.2/E9_2_measured_rules.py              (full run)
    python experiments/E9.2/E9_2_measured_rules.py --smoke      (pipeline check)
    python experiments/E9.2/E9_2_measured_rules.py --resume results/E9.2/<runstamp>

Outputs per run: results/E9.2/<runstamp>/{config.json, fpr.csv, contrasts.csv,
detection.csv, det_contrasts.csv, calibration.csv, primary.csv,
records/<configuration>.npz, partial/<configuration>.json}, logs/E9.2/E9.2_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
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
from pcm_drift import io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402

from E3_1_backtest_scale import (LIB_MODULES, bca_interval, edges_of, percentile_interval,  # noqa: E402
                                 quantile_from_hist, spreads)
from E9_config import E9Config  # noqa: E402
from E9_measured_statistics import t_grid_of, window_top  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import array_stats, bca_p, build_laws  # noqa: E402
from E8_3_rule_comparison import (above_cells, array_ratio, cusum_counts, cusum_h, det_contrast,  # noqa: E402
                                  excess_counts, ewma_from, ewma_prev, ewma_stats, file_hashes, h_from_counts, holm,
                                  interp_counts, kstar_window, window_counts, window_power, write_csv)
from E9_2_config import CONFIGURATIONS, ENSEMBLES, FAULTS, READOUTS, RULES, E92Config  # noqa: E402

KIND = dict(RULES)
CUSUM_RULES = [n for n, k in RULES if k == "cusum"]
CELL_RULES = [n for n, k in RULES if k != "cusum"]
METRICS = ("fpr", "alarm")
CLASS = {"const_t0": "plain", "band": "plain", "probe": "probe",
         "ewma_g6": "ewma_g6", "ewma_g10": "ewma_g10", "ewma_p6": "ewma_p6", "ewma_p10": "ewma_p10"}
AGE_IDX = {"const_eol": lambda ti, T: T - 1, "const_age": lambda ti, T: ti,
           "const_age_prev": lambda ti, T: max(ti - 1, 0), "const_age_next": lambda ti, T: min(ti + 1, T - 1)}
CUSUM_K = {"cusum_t0": "k", "cusum_band": "k", "cusum_probe": "k", "cusum_probe_k1": "k1", "cusum_probe_k01": "k01"}
STATIC = ("const_t0", "const_eol", "const_age", "const_age_prev", "const_age_next", "band")


def tag_of(ens, trt):
    return f"{ens}__{trt}"


def stats_at(e9, e11, dev, g_min, a, branch, branch_x, t_grid, lw, ti):
    """E11's statistics of one array at t_grid[ti]. The generator runs over the grid up to ti, so every draw
    equals that of a pass over the whole grid."""
    last = None
    for tj, out, outf, scale in array_stats(e9, e11, dev, g_min, e11.m, e11.c, a, branch, branch_x,
                                            t_grid[:ti + 1], lw):
        last = (out, outf, scale)
    return last


def inputs_of(e9, branch, m, c, a, n_mvm):
    """The inputs of an array (E9's input stream, its only draw)."""
    ss = np.random.SeedSequence([e9.seed_base, branch, m, c, a])
    return np.random.default_rng(ss.spawn(4)[3]).random((n_mvm, e9.R))


# ---------------------------------------------------------------------------
# one configuration: an evaluation ensemble with one read-noise treatment
# ---------------------------------------------------------------------------

def run_configuration(ci_, ens_i, trt, e9, e11, e92, lw, t_grid, ensembles, log):
    tc0 = time.perf_counter()
    ens, branch, n_eval = ensembles[ens_i]
    vname, dname, g_min, _, _, _ = E11_VARIANTS[0]
    dev = MODELS[dname]
    m, c = e92.m, e92.c
    lam = c / m
    T, N = len(t_grid), e9.n_mvm
    K, R, C = e9.C // m, e9.R, e9.C
    n_cal = e92.n_cal
    edges = edges_of(e9)
    log_e = np.log(edges)
    nb = len(edges) + 1
    mid = e9.hist_bins // 2
    fpr0 = e11.fpr0
    rho = {ro: np.asarray(lw["base"][(f"band_{ro}", trt)]) for ro in READOUTS}
    rho_p = {ro: np.asarray(lw["base"][(f"probe_{ro}", trt)]) for ro in READOUTS}
    sig_p0 = float(lw["sig_abs"][("probe_direct", trt)][0])
    kval = {"k": e92.cusum_k, "k1": e92.cusum_k_large, "k01": e92.cusum_k_small}
    bx_cal = e11.branch_extra_cal
    bx_eval = e11.branch_extra_eval + (branch - e9.branch_eval)
    tag = tag_of(ens, trt)

    def hist_rel(stat, thr):
        return np.bincount(np.searchsorted(thr * edges, stat.ravel(), side="left"), minlength=nb).astype(np.int32)

    # ---------------- calibration at t0 --------------------------------------------------------
    theta, hcal = {}, {}
    store0 = {cl: [] for cl in ("plain", "probe", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10")}
    x0_cal = np.empty((n_cal, K, N))
    for i in range(n_cal):
        out, outf, scale = stats_at(e9, e11, dev, g_min, i, e9.branch_cal, bx_cal, t_grid, lw, 0)
        z = out[("band_direct", trt)][0]                             # s(t0) = 1: both readouts equal
        zp = out[("probe_direct", trt)][0]
        store0["plain"].append(np.abs(z))
        store0["probe"].append(np.abs(zp))
        for s_ in e92.ewma_shifts:
            ug, up = ewma_stats(z, s_, e92.ewma_passes)
            store0[f"ewma_g{s_}"].append(np.abs(ug))
            store0[f"ewma_p{s_}"].append(np.abs(up))
        x0_cal[i] = (zp / sig_p0).T
    for cl, xs in store0.items():
        theta[cl] = float(np.quantile(np.concatenate([x.ravel() for x in xs]), 1.0 - fpr0))
        hcal[cl] = np.stack([hist_rel(x, theta[cl]) for x in xs])
    del store0
    # the age table: the (1 - FPR0) quantile of |z| over the calibration ensemble at every grid point
    theta_t = {ro: np.empty(T) for ro in READOUTS}
    hcal_t = {ro: np.empty((n_cal, T, nb), np.int32) for ro in READOUTS}
    for ti in range(T):
        vals = {ro: [] for ro in READOUTS}
        for i in range(n_cal):
            out, outf, scale = stats_at(e9, e11, dev, g_min, i, e9.branch_cal, bx_cal, t_grid, lw, ti)
            for ro in READOUTS:
                vals[ro].append(np.abs(out[(f"band_{ro}", trt)][0]))
        for ro in READOUTS:
            theta_t[ro][ti] = float(np.quantile(np.concatenate([x.ravel() for x in vals[ro]]), 1.0 - fpr0))
            hcal_t[ro][:, ti] = np.stack([hist_rel(x, theta_t[ro][ti]) for x in vals[ro]])
        del vals
    for ro in READOUTS:
        if theta_t[ro][0] != theta["plain"]:
            raise RuntimeError("the t0 entry of the age table differs from theta0")
    h_star = {kk: cusum_h(x0_cal, kval[kk], fpr0, e92) for kk in kval}
    hf = np.exp(np.linspace(math.log(e92.h_lo), math.log(e92.h_hi), e92.n_h))
    hf[e92.n_h // 2] = 1.0
    hm = 2.0 ** (np.arange(e92.hm_exp[0], e92.hm_exp[1] + 1) / e92.hm_exp[2])
    h_all = np.unique(np.concatenate([hf, hm]))
    i_f = np.searchsorted(h_all, hf)
    i_m = np.searchsorted(h_all, hm)
    i_1 = int(i_f[e92.n_h // 2])
    ccal = {kk: cusum_counts(x0_cal, kval[kk], h_star[kk] * hf, want_any=False)[0].sum(axis=2).T for kk in kval}
    del x0_cal
    log.info("config %s: sigma_p0 %.6g, theta0 %.6g, theta_probe %.6g, ewma k %s, h %s, theta(t) ratio %s, direct %s",
             tag, sig_p0, theta["plain"], theta["probe"],
             {cl: round(theta[cl], 5) for cl in theta if cl.startswith("ewma")},
             {f"k={kval[kk]:g}": round(h_star[kk], 5) for kk in kval},
             np.round(theta_t["ratio"], 5).tolist(), np.round(theta_t["direct"], 5).tolist())

    def thr_of(name, ro, ti):
        if name in AGE_IDX:
            return theta_t[ro][AGE_IDX[name](ti, T)]
        if name == "band":
            return theta["plain"] * rho[ro][ti]
        if name == "probe":
            return theta["probe"] * rho_p[ro][ti]
        return theta[CLASS[name]]                                    # const_t0 and the EWMA rules

    def cusum_scale(name, ro, ti):
        if name == "cusum_t0":
            return 1.0
        if name == "cusum_band":
            return rho[ro][ti]
        return rho_p[ro][ti]

    # replicate and jackknife factors of every calibration class
    brng = np.random.default_rng(np.random.SeedSequence([e92.seed_base, e92.branch_bootstrap, ens_i]))
    wc_all = np.stack([np.bincount(brng.integers(0, n_cal, n_cal), minlength=n_cal) for _ in range(e9.n_boot)])
    we_all = np.stack([np.bincount(brng.integers(0, n_eval, n_eval), minlength=n_eval)
                       for _ in range(e9.n_boot)]).astype(np.float64)
    fac, fac_jk = {}, {}
    for cl, h in hcal.items():
        tot = h.sum(axis=0)
        fac[cl] = np.array([quantile_from_hist(w @ h, log_e, 1.0 - fpr0) for w in wc_all])
        fac_jk[cl] = np.array([quantile_from_hist(tot - h[j], log_e, 1.0 - fpr0) for j in range(n_cal)])
    for ro in READOUTS:
        h = hcal_t[ro]
        tot = h.sum(axis=0)
        fac[("t", ro)] = np.array([[quantile_from_hist(w @ h[:, ti], log_e, 1.0 - fpr0) for ti in range(T)]
                                   for w in wc_all])
        fac_jk[("t", ro)] = np.array([[quantile_from_hist(tot[ti] - h[j, ti], log_e, 1.0 - fpr0)
                                       for ti in range(T)] for j in range(n_cal)])
    tot_c = float(N * K)
    log_hf = {kk: np.log(h_star[kk] * hf) for kk in kval}
    log_hm = {kk: np.log(h_star[kk] * hm) for kk in kval}
    hb_star, hj_star = {}, {}
    for kk in kval:
        hb = np.empty(e9.n_boot)
        for b, w in enumerate(wc_all):
            lh = h_from_counts((w @ ccal[kk]) / (w.sum() * tot_c), log_hf[kk], fpr0)
            hb[b] = math.exp(lh) if lh is not None else float("nan")
        ctot = ccal[kk].sum(axis=0)
        hj = np.empty(n_cal)
        for j in range(n_cal):
            lh = h_from_counts((ctot - ccal[kk][j]) / ((n_cal - 1) * tot_c), log_hf[kk], fpr0)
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
            lo_ = min(e9.window_lo, float(fb.min()), float(fj.min()))
            hi_ = max(e9.window_hi, float(fb.max()), float(fj.max()))
            j_lo = max(int(np.searchsorted(log_e, np.log(lo_), side="left")) - 1, 1)
            j_hi = min(int(np.searchsorted(log_e, np.log(hi_), side="left")), len(log_e) - 2)
            win[(name, ro)] = (j_lo, j_hi, lo_, hi_)

    # ---------------- faults: offset positions drawn once per ensemble ----------------------------
    frng = np.random.default_rng(np.random.SeedSequence([e92.seed_base, e92.branch_fault, ens_i]))
    trials = {}
    for fname, fkind, size in FAULTS:
        if fkind == "e11":
            continue
        n_tr = e92.n_trials
        trials[fname] = {"kind": fkind, "size": size, "aa": frng.integers(0, n_eval, n_tr),
                         "rows": frng.integers(0, R, n_tr),
                         "cols": frng.integers(0, K if fkind == "checksum_offset" else C, n_tr),
                         "sg": np.where(frng.integers(0, 2, n_tr) == 0, 1.0, -1.0)}
        trials[fname]["grp"] = trials[fname]["cols"] if fkind == "checksum_offset" else trials[fname]["cols"] // m
    e11_faults = [f for f, k, _ in FAULTS if k == "e11"]
    fault_ti = [t_grid.index(t) for t in e92.fault_t if t in t_grid]
    need = {a: {0} for a in range(n_eval)}                          # groups kept per array for the faults
    for tr in trials.values():
        for a, g in zip(tr["aa"], tr["grp"]):
            need[int(a)].add(int(g))

    # ---------------- evaluation --------------------------------------------------------------
    rec = {}
    for name, kind in RULES:
        for ro in READOUTS:
            r_ = {"cnt": np.zeros((n_eval, T, K), np.int32), "any": np.zeros((n_eval, T), np.int32),
                  "s1": np.zeros((n_eval, T, K)), "s2": np.zeros((n_eval, T, K)), "pool": np.zeros((T, nb), np.int64)}
            for w in e92.window_n:
                r_[f"whist{w}"] = np.zeros((T, w + 1), np.int64)
            if name in CELL_RULES:
                j_lo, j_hi = win[(name, ro)][:2]
                nw = j_hi - j_lo + 2
                for hk in ("hb", "mb"):
                    r_[hk] = np.zeros((n_eval, T, nw), np.int32)
                    r_[hk + "_above"] = np.zeros((n_eval, T), np.int32)
            if kind == "cusum":
                r_["hcnt"] = np.zeros((n_eval, T, e92.n_h), np.int32)
                r_["hany"] = np.zeros((n_eval, T, e92.n_h), np.int32)
                r_["pool_h"] = np.zeros((T, len(hm)), np.int64)
                r_["grid_centre_equal"] = True
            rec[(name, ro)] = r_
    A0 = np.empty((n_eval, N, K))                                    # x-bar P0 per inference and group
    scales = np.zeros((n_eval, T))
    det_rows, det_raw, matched, kstar, r2_dev = [], {}, {}, {}, []
    inputs_ok = True
    for ti, t in enumerate(t_grid):
        tct = time.perf_counter()
        keep = ti in fault_ti
        cur = {}
        cs_stream = {(nm, ro): np.empty((n_eval, K, N)) for nm in ("stale", "probe") for ro in READOUTS}
        for a in range(n_eval):
            out, outf, scale = stats_at(e9, e11, dev, g_min, a, branch, bx_eval, t_grid, lw, ti)
            r = out[("band_direct", trt)][0]
            u = out[("probe_direct", trt)][0]
            s = float(scale[1])
            scales[a, ti] = s
            if ti == 0:
                A0[a] = r - u
            if keep:
                X = inputs_of(e9, branch, m, c, a, N)
                xbar = X.mean(axis=1)
                dif = r - u                                          # x-bar P(t) of E11's probe
                p_est = dif[0] / xbar[0]
                inputs_ok &= bool(np.abs(dif - xbar[:, None] * p_est[None, :]).max()
                                  <= 1e-9 * max(float(np.abs(dif).max()), 1e-300))
                grp = sorted(need[a])
                dv = {}
                for fname, tr in trials.items():
                    sel = np.flatnonzero(tr["aa"] == a)
                    dv[fname] = (sel, X[:, tr["rows"][sel]].T.copy())
                cur[a] = {"r": {g: r[:, g].copy() for g in grp}, "u": {g: u[:, g].copy() for g in grp},
                          "A0": {g: A0[a][:, g].copy() for g in grp}, "s": s, "xbar": xbar, "dev": dv,
                          "e11": {f: (outf[("band_direct", trt)][0][f].copy(), outf[("probe_direct", trt)][0][f].copy())
                                  for f in e11_faults}}
            for ro in READOUTS:
                z = out[(f"band_{ro}", trt)][0]
                zp = out[(f"probe_{ro}", trt)][0]
                cs_stream[("stale", ro)][a] = ((zp if ti == 0 else z - A0[a]) / sig_p0).T
                cs_stream[("probe", ro)][a] = zp.T
                if keep:
                    cur[a][("msq", ro)] = (z * z).mean(axis=1)
                stats = {}
                for s_ in e92.ewma_shifts:
                    ug, up = ewma_stats(z, s_, e92.ewma_passes)
                    stats[f"ewma_g{s_}"] = (np.abs(ug), ug, thr_of(f"ewma_g{s_}", ro, ti))
                    stats[f"ewma_p{s_}"] = (np.abs(up), up, thr_of(f"ewma_p{s_}", ro, ti))
                az = np.abs(z)
                for name in STATIC:
                    stats[name] = (az, z, thr_of(name, ro, ti))
                stats["probe"] = (np.abs(zp), zp, thr_of("probe", ro, ti))
                for name in CELL_RULES:
                    R_ = rec[(name, ro)]
                    st, sgn, thr = stats[name]
                    al = st > thr
                    zz = sgn / thr
                    full = np.bincount(np.searchsorted(thr * edges, st.ravel(), side="left"), minlength=nb)
                    R_["pool"][ti] += full
                    j_lo, j_hi = win[(name, ro)][:2]
                    R_["hb"][a, ti], R_["hb_above"][a, ti] = full[j_lo:j_hi + 2], full[j_hi + 2:].sum()
                    fm = np.bincount(np.searchsorted(thr * edges, st.max(axis=1), side="left"), minlength=nb)
                    R_["mb"][a, ti], R_["mb_above"][a, ti] = fm[j_lo:j_hi + 2], fm[j_hi + 2:].sum()
                    R_["cnt"][a, ti] = al.sum(axis=0)
                    R_["any"][a, ti] = al.any(axis=1).sum()
                    R_["s1"][a, ti] = zz.sum(axis=0)
                    R_["s2"][a, ti] = (zz * zz).sum(axis=0)
                    for w in e92.window_n:
                        R_[f"whist{w}"][ti] += np.bincount(window_counts(al, w).ravel(), minlength=w + 1)
        # CUSUM on every evaluation array at once
        for ro in READOUTS:
            for name in CUSUM_RULES:
                kk = CUSUM_K[name]
                if name in ("cusum_t0", "cusum_band"):
                    x = cs_stream[("stale", ro)] / cusum_scale(name, ro, ti)
                else:
                    x = cs_stream[("probe", ro)] / (sig_p0 * cusum_scale(name, ro, ti))
                cnt, anyc, _, _ = cusum_counts(x, kval[kk], h_star[kk] * h_all)
                c1, a1, _, wn = cusum_counts(x, kval[kk], [h_star[kk]], windows=e92.window_n)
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
                for w in e92.window_n:
                    R_[f"whist{w}"][ti] += np.bincount(wn[w][0].ravel(), minlength=w + 1)
                hx = np.concatenate([hb_star[kk], hj_star[kk]])
                if np.isfinite(hx).all():
                    xs = x[:e92.r2_arrays]
                    direct = cusum_counts(xs, kval[kk], [hx.min(), hx.max()], want_any=False)[0]
                    grid = cnt[i_f][:, :e92.r2_arrays].sum(axis=2).T.astype(float)
                    for j_, hv in enumerate((hx.min(), hx.max())):
                        ip = interp_counts(grid, log_hf[kk], math.log(hv)).sum()
                        dvv = float(direct[j_].sum())
                        r2_dev.append(abs(ip - dvv) / max(dvv, 1.0))
                del x
        del cs_stream
        for name, kind in RULES:
            for ro in READOUTS:
                R_ = rec[(name, ro)]
                if kind == "cusum":
                    lh = h_from_counts(R_["pool_h"][ti] / (n_eval * tot_c), log_hm[CUSUM_K[name]], fpr0,
                                       log_rate=True)
                    matched[(name, ro, ti)] = None if lh is None else math.exp(lh) / h_star[CUSUM_K[name]]
                else:
                    pool = R_["pool"][ti]
                    cum_top = pool[::-1].cumsum()[::-1]
                    ok = cum_top[1] >= fpr0 * pool.sum() >= cum_top[-1]
                    matched[(name, ro, ti)] = quantile_from_hist(pool, log_e, 1.0 - fpr0) if ok else None
                for w in e92.window_n:
                    kstar[(name, ro, ti, w)] = kstar_window(R_[f"whist{w}"][ti], e92.window_alpha)
        if keep:
            det_rows += fault_detection(ti, t, ens, trt, cur, trials, e11_faults, matched, kstar, thr_of,
                                        cusum_scale, h_star, kval, sig_p0, lam, N, K, e92, det_raw)
        del cur
        log.info("config %s, t/t0 %g done (%.1f s)", tag, t, time.perf_counter() - tct)

    # ---------------- rates, intervals, contrasts -------------------------------------------------
    den = {"fpr": tot_c, "alarm": float(N)}
    est, boot, jkc, jke, ok_exact, ok_win = {}, {}, {}, {}, True, True
    records = {"t_rel": np.asarray(t_grid), "w_cal": wc_all.astype(np.int16), "w_eval": we_all.astype(np.int16),
               "log_edges": log_e, "h_factors": hf, "h_matched_factors": hm, "scales": scales,
               "sigma_p0": np.float64(sig_p0)}
    for kk in kval:
        records[f"h_star_{kk}"] = np.float64(h_star[kk])
        records[f"h_boot_{kk}"] = hb_star[kk]
        records[f"h_jk_{kk}"] = hj_star[kk]
        records[f"cusum_cal_counts_{kk}"] = ccal[kk].astype(np.int32)
    rows_f, cal_rows = [], []
    for name, kind in RULES:
        for ro in READOUTS:
            R_ = rec[(name, ro)]
            key = (name, ro)
            for met in METRICS:
                exact = (R_["cnt"].sum(axis=-1) if met == "fpr" else R_["any"]).astype(np.float64)
                k_ = (name, ro, met)
                est[k_] = exact.sum(0) / (n_eval * den[met])
                jke[k_] = (exact.sum(0) - exact) / ((n_eval - 1) * den[met])
                if kind == "cusum":
                    kk = CUSUM_K[name]
                    cc = (R_["hcnt"] if met == "fpr" else R_["hany"]).astype(np.float64)
                    if not (np.array_equal(cc[:, :, e92.n_h // 2], exact) and R_["grid_centre_equal"]):
                        ok_exact = False
                    lh_b, lh_j = np.log(hb_star[kk]), np.log(hj_star[kk])
                    if (not np.isfinite(lh_b).all()) or (not np.isfinite(lh_j).all()) or \
                            min(lh_b.min(), lh_j.min()) < log_hf[kk][0] or max(lh_b.max(), lh_j.max()) > log_hf[kk][-1]:
                        ok_win = False
                        boot[k_] = np.full((e9.n_boot, T), np.nan)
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
                records[f"{name}__{ro}__{met}_jk_cal"] = jkc[k_]
            for k2, v2 in R_.items():
                if isinstance(v2, np.ndarray):
                    records[f"{name}__{ro}__{k2}"] = v2
            for ti, t in enumerate(t_grid):
                thr_v = h_star[CUSUM_K[name]] if kind == "cusum" else thr_of(name, ro, ti)
                row = {"ensemble": ens, "read_noise": trt, "m": m, "c": c, "rule": name, "kind": kind, "readout": ro,
                       "t_rel": t, "n_cal": n_cal, "n_eval": n_eval, "threshold": float(thr_v),
                       "interval": "two_stage",
                       "matched_factor": matched[(name, ro, ti)] if matched[(name, ro, ti)] is not None else ""}
                if kind == "cusum":
                    row["cusum_k"] = kval[CUSUM_K[name]]
                    row["scale_factor"] = float(cusum_scale(name, ro, ti))
                for w in e92.window_n:
                    kw, gw, fw = kstar[(name, ro, ti, w)]
                    row[f"kstar_{w}"], row[f"gamma_{w}"], row[f"window_share_at_kstar_{w}"] = kw, gw, fw
                for met in METRICS:
                    k_ = (name, ro, met)
                    bb = boot[k_][:, ti]
                    jj = [jkc[k_][:, ti], jke[k_][:, ti]]
                    if np.isfinite(bb).all():
                        lo, hi = bca_interval(bb, est[k_][ti], jj, e9.ci_level)
                        plo, phi = percentile_interval(bb, e9.ci_level)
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
                    jj = [jkc[A_][:, ti] - jkc[B_][:, ti], jke[A_][:, ti] - jke[B_][:, ti]]
                    lo, hi = bca_interval(bd, dlt, jj, e9.ci_level)
                    rows_c.append({"ensemble": ens, "read_noise": trt, "readout": ro, "rule": name, "base": "band",
                                   "metric": met, "t_rel": t, "a": float(est[A_][ti]), "b": float(est[B_][ti]),
                                   "diff": dlt, "diff_lo": lo, "diff_hi": hi, "p_bca": bca_p(bd, dlt, jj),
                                   "interval": "two_stage"})
    det_c = detection_contrasts(det_raw, we_all, n_eval, e9, ens, trt)
    for cl in theta:
        lo_p, hi_p = percentile_interval(fac[cl], e9.ci_level)
        cal_rows.append({"ensemble": ens, "read_noise": trt, "class": cl, "readout": "both", "t_rel": 1.0,
                         "value": theta[cl], "ci_lo": theta[cl] * lo_p, "ci_hi": theta[cl] * hi_p})
        records[f"class_{cl}__hcal"] = hcal[cl]
        records[f"class_{cl}__value"] = np.float64(theta[cl])
    for ro in READOUTS:
        for ti, t in enumerate(t_grid):
            lo_p, hi_p = percentile_interval(fac[("t", ro)][:, ti], e9.ci_level)
            cal_rows.append({"ensemble": ens, "read_noise": trt, "class": "age_table", "readout": ro, "t_rel": t,
                             "value": float(theta_t[ro][ti]), "ci_lo": float(theta_t[ro][ti] * lo_p),
                             "ci_hi": float(theta_t[ro][ti] * hi_p)})
        records[f"age_table__{ro}__hcal"] = hcal_t[ro]
        records[f"age_table__{ro}__value"] = theta_t[ro]
    for kk in kval:
        hb = hb_star[kk]
        lo_p, hi_p = percentile_interval(hb, e9.ci_level) if np.isfinite(hb).all() else (np.nan, np.nan)
        cal_rows.append({"ensemble": ens, "read_noise": trt, "class": f"cusum_h_k{kval[kk]:g}", "readout": "both",
                         "t_rel": 1.0, "value": h_star[kk], "ci_lo": lo_p, "ci_hi": hi_p})
    cal_rows.append({"ensemble": ens, "read_noise": trt, "class": "sigma_p0", "readout": "both", "t_rel": 1.0,
                     "value": sig_p0, "ci_lo": "", "ci_hi": ""})
    for k_, v_ in det_raw.items():
        records["det__" + "__".join(str(x) for x in k_)] = v_
    # identities at t0: const_t0 = const_age = band; the CUSUM rules with k = 0.35; both readouts of every rule
    # whose t0 threshold is a t0 quantity (all but const_eol and const_age_next)
    ident = True
    for ro in READOUTS:
        for grp in (("const_t0", "const_age", "band"), ("cusum_t0", "cusum_band", "cusum_probe")):
            a0 = rec[(grp[0], ro)]
            for g_ in grp[1:]:
                ident &= bool(np.array_equal(rec[(g_, ro)]["cnt"][:, 0], a0["cnt"][:, 0]) and
                              np.array_equal(rec[(g_, ro)]["any"][:, 0], a0["any"][:, 0]))
    for name, kind in RULES:
        if name in ("const_eol", "const_age_next"):                 # entries of later grid points
            continue
        ident &= bool(np.array_equal(rec[(name, "ratio")]["cnt"][:, 0], rec[(name, "direct")]["cnt"][:, 0]) and
                      np.array_equal(rec[(name, "ratio")]["any"][:, 0], rec[(name, "direct")]["any"][:, 0]))
    ident &= bool(np.all(scales[:, 0] == 1.0))
    r2_max = float(max(r2_dev)) if r2_dev else float("nan")
    worst = {}
    for r in rows_f:
        kk_ = (r["rule"], r["readout"])
        worst[kk_] = max(worst.get(kk_, 0.0), r["fpr_hi"] if np.isfinite(r["fpr_hi"]) else np.inf)
    log.info("config %s: largest upper bound of the false-alarm rate: %s; cells exact %s, factors inside the stored "
             "cells %s; identities at t0 %s; inputs regenerated equal %s; CUSUM grid against direct runs: largest "
             "relative difference %.4f; %.1f s", tag, ", ".join(f"{k_[0]}/{k_[1]} {v_:.4f}" for k_, v_ in worst.items()),
             ok_exact, ok_win, ident, inputs_ok, r2_max, time.perf_counter() - tc0)
    ok = {"exact": ok_exact, "window": ok_win, "identities": ident, "inputs": inputs_ok,
          "cusum_grid": bool(np.isfinite(r2_max) and r2_max <= e92.r2_tol), "cusum_grid_max": r2_max}
    return rows_f, rows_c, det_rows, det_c, cal_rows, records, ok


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------

def fault_detection(ti, t, ens, trt, cur, trials, e11_faults, matched, kstar, thr_of, cusum_scale, h_star, kval,
                    sig_p0, lam, N, K, e92, det_raw, chunk=500):
    """Detection at one time point. Every fault is persistent and present in the whole stream of its group; it
    appears after the reads made at deployment (P0). States: static (rules without a reference or estimator),
    onset (the probe of the time point, or the estimator, from before the fault; every CUSUM starts at 0 with the
    fault present) and steady (the probe read with the fault; the EWMA estimator fed by the faulty stream)."""
    acc = {}
    aa_all = np.array(sorted(cur))

    def cases():
        # E11's faults of group 0 of every evaluation array: the faulty residual and the probe statistic with the
        # probe read with the fault present, as E11 forms them
        for fname in e11_faults:
            for c0 in range(0, len(aa_all), chunk):
                arr_of = aa_all[c0:c0 + chunk]
                gi = np.zeros(len(arr_of), int)
                r_g = np.stack([cur[int(a)]["r"][0] for a in arr_of])
                u_g = np.stack([cur[int(a)]["u"][0] for a in arr_of])
                rf = np.stack([cur[int(a)]["e11"][fname][0] for a in arr_of])
                uf = np.stack([cur[int(a)]["e11"][fname][1] for a in arr_of])
                yield fname, arr_of, gi, r_g, rf, u_g, u_g + (rf - r_g), uf
        # offsets: the residual changes by wgt x_i e, the probe residual by wgt e
        for fname, tr in trials.items():
            n_tr = len(tr["aa"])
            wgt = 1.0 if tr["kind"] == "checksum_offset" else -lam
            delta = tr["sg"] * tr["size"]
            xi = np.empty((n_tr, N))
            for a, ca in cur.items():
                sel, xr = ca["dev"][fname]
                if sel.size:
                    xi[sel] = xr
            for c0 in range(0, n_tr, chunk):
                idx = np.arange(c0, min(c0 + chunk, n_tr))
                arr_of = tr["aa"][idx]
                gi = tr["grp"][idx]
                r_g = np.stack([cur[int(a)]["r"][int(g)] for a, g in zip(arr_of, gi)])
                u_g = np.stack([cur[int(a)]["u"][int(g)] for a, g in zip(arr_of, gi)])
                xb = np.stack([cur[int(a)]["xbar"] for a in arr_of])
                ch = wgt * delta[idx, None] * xi[idx]
                yield fname, arr_of, gi, r_g, r_g + ch, u_g, u_g + ch, u_g + ch - wgt * delta[idx, None] * xb

    def put(key, fields):
        a_ = acc.setdefault(key, {k: [] for k in fields})
        for k, v in fields.items():
            a_[k].append(v)

    def alarms_of(x):
        if isinstance(x, tuple):
            cnt, first, wn = x
            return cnt / N, first, wn
        first = np.where(x.any(axis=1), x.argmax(axis=1), N)
        return x.sum(axis=1) / N, first, {w: window_counts(x[..., None], w)[..., 0] for w in e92.window_n}

    for fname, arr_of, gi, r_g, r1, u_g, u_on, u_st in cases():
        n = len(arr_of)
        s_a = np.array([cur[int(a)]["s"] for a in arr_of])
        A0g = np.stack([cur[int(a)]["A0"][int(g)] for a, g in zip(arr_of, gi)])
        for ro in READOUTS:
            sc = s_a if ro == "ratio" else np.ones(n)
            msq = np.stack([cur[int(a)][("msq", ro)] for a in arr_of])
            z_h = sc[:, None] * r_g
            z_f = sc[:, None] * r1
            zp_h = sc[:, None] * u_g
            zp_on = sc[:, None] * u_on
            zp_st = sc[:, None] * u_st
            if ti == 0:                               # P(t0) = P0: the stale statistic is the probe statistic
                v_h, v_f = zp_h / sig_p0, zp_on / sig_p0
            else:
                v_h, v_f = (z_h - A0g) / sig_p0, (z_f - A0g) / sig_p0
            st = {}

            def thr_pair(name, uf, uh, thr):
                mf = matched[(name, ro, ti)]
                return (uf > thr, uh > thr, None if mf is None else uf > mf * thr,
                        None if mf is None else uh > mf * thr)

            for name in STATIC:
                st[(name, "static")] = thr_pair(name, np.abs(z_f), np.abs(z_h), thr_of(name, ro, ti))
            thr = thr_of("probe", ro, ti)
            st[("probe", "onset")] = thr_pair("probe", np.abs(zp_on), np.abs(zp_h), thr)
            st[("probe", "steady")] = thr_pair("probe", np.abs(zp_st), np.abs(zp_h), thr)
            for s__ in e92.ewma_shifts:
                vg_h = ewma_prev(z_h * z_h, s__, e92.ewma_passes)
                vp_h = ewma_prev(msq, s__, e92.ewma_passes)
                msq_f = msq + (z_f * z_f - z_h * z_h) / K
                for nm, vh, xf in ((f"ewma_g{s__}", vg_h, z_f * z_f), (f"ewma_p{s__}", vp_h, msq_f)):
                    thr = thr_of(nm, ro, ti)
                    uh = np.abs(z_h) / np.sqrt(vh)
                    u_s = np.abs(z_f) / np.sqrt(ewma_prev(xf, s__, e92.ewma_passes))
                    u_o = np.abs(z_f) / np.sqrt(ewma_from(xf, s__, vh[:, :1]))
                    st[(nm, "steady")] = thr_pair(nm, u_s, uh, thr)
                    st[(nm, "onset")] = thr_pair(nm, u_o, uh, thr)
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
                ch_, _, fh, wh = cusum_counts(xh, kval[kk], hs, want_any=False, want_first=True, windows=e92.window_n)
                for st_, xf in pairs:
                    cf, _, ff, wf = cusum_counts(xf, kval[kk], hs, want_any=False, want_first=True,
                                                 windows=e92.window_n)
                    st[(name, st_)] = ((cf[0], ff[0], {w: wf[w][0] for w in wf}),
                                       (ch_[0], fh[0], {w: wh[w][0] for w in wh}),
                                       None if mf is None else (cf[1], ff[1], {w: wf[w][1] for w in wf}),
                                       None if mf is None else (ch_[1], fh[1], {w: wh[w][1] for w in wh}))
            for (name, st_), (af, ah, amf, amh) in st.items():
                f = {"arr": np.asarray(arr_of, np.int32), "grp": np.asarray(gi, np.int32)}
                f["pf"], f["ff"], wf = alarms_of(af)
                f["ph"], f["fh"], wh = alarms_of(ah)
                for w in e92.window_n:
                    f[f"wf{w}"] = window_power(wf[w], kstar[(name, ro, ti, w)])
                    f[f"wh{w}"] = window_power(wh[w], kstar[(name, ro, ti, w)])
                if amf is not None:
                    f["pmf"] = alarms_of(amf)[0]
                    f["pmh"] = alarms_of(amh)[0]
                put((fname, ro, name, st_, f"{t:g}"), f)
    rows = []
    for key, a_ in acc.items():
        v = {k: np.concatenate(x) for k, x in a_.items()}
        for k in v:
            det_raw[key + (k,)] = v[k].astype(np.int32) if k in ("ff", "fh", "arr", "grp") else v[k]
        row = {"ensemble": ens, "read_noise": trt, "fault": key[0], "readout": key[1], "rule": key[2],
               "state": key[3], "t_rel": t, "n_trials": len(v["pf"]), "detection": float(v["pf"].mean()),
               "fpr_pair": float(v["ph"].mean()), "excess": float((v["pf"] - v["ph"]).mean()),
               "interval": "eval_only_thresholds_fixed"}
        lat = key[3] != "steady"
        for n_ in e92.latency_n:
            row[f"first_within_{n_}"] = float((v["ff"] < n_).mean()) if lat else ""
            row[f"first_within_{n_}_fault_free"] = float((v["fh"] < n_).mean()) if lat else ""
        for w in e92.window_n:
            row[f"window_power_{w}"] = float(v[f"wf{w}"].mean())
            row[f"window_fpr_pair_{w}"] = float(v[f"wh{w}"].mean())
            row[f"kstar_{w}"], row[f"gamma_{w}"] = kstar[(key[2], key[1], ti, w)][:2]
        if "pmf" in v and len(v["pmf"]) == len(v["pf"]):
            row["detection_matched"], row["fpr_pair_matched"] = float(v["pmf"].mean()), float(v["pmh"].mean())
        else:
            row["detection_matched"] = row["fpr_pair_matched"] = ""
        rows.append(row)
    return rows


def detection_contrasts(det_raw, we_all, n_eval, e9, ens, trt):
    """Per fault, rule, readout, state and t: the detection rate, the paired excess and the window powers with
    percentile intervals over arrays (thresholds fixed), and the paired excess minus the band's on the same trials
    (BCa, evaluation jackknife)."""
    out = []
    for k in sorted({k[:5] for k in det_raw}):
        arr = det_raw[k + ("arr",)]
        pf, ph = det_raw[k + ("pf",)], det_raw[k + ("ph",)]
        row = {"ensemble": ens, "read_noise": trt, "fault": k[0], "readout": k[1], "rule": k[2], "state": k[3],
               "t_rel": float(k[4]), "interval": "eval_only_thresholds_fixed"}
        for nm, vals in (("detection", pf), ("excess", pf - ph), ("window_power_10", det_raw[k + ("wf10",)]),
                         ("window_power_100", det_raw[k + ("wf100",)])):
            e_, bt, _ = array_ratio(arr, vals, we_all, n_eval)
            row[nm] = e_
            row[nm + "_lo"], row[nm + "_hi"] = percentile_interval(bt, e9.ci_level)
        base = (k[0], k[1], "band", "static", k[4])
        if k[2] != "band" and base + ("pf",) in det_raw:
            e_, bt, jk = array_ratio(arr, excess_counts(det_raw, k, base, e9.n_mvm), we_all, n_eval)
            e_, bt, jk = e_ / e9.n_mvm, bt / e9.n_mvm, jk / e9.n_mvm
            lo, hi = bca_interval(bt, e_, [jk], e9.ci_level)
            row.update({"excess_minus_band": e_, "excess_minus_band_lo": lo, "excess_minus_band_hi": hi,
                        "p_bca": bca_p(bt, e_, [jk])})
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# reproduction, primary claims
# ---------------------------------------------------------------------------

def reproduce(run_dir, e92, e11_faults, t_grid, fault_t, ensembles, log):
    """R0: on the ensemble of E11's arrays, the band and the probe of both readouts and both read-noise treatments
    equal E11's records (counts per array, group and t, alarmed inferences, thresholds), and so do their detection
    rates of E11's faults (band static, probe steady) at the fault time points."""
    f = ROOT / "results" / "E11" / e92.r0_e11_run / "records" / f"{E11_VARIANTS[0][0]}.npz"
    if not f.exists():
        return 0, False, [str(f.relative_to(ROOT))]
    ref = np.load(f)
    n_ok, ok = 0, True
    ens = ensembles[0][0]
    for trt in ("per_time", "per_inference"):
        mine = np.load(run_dir / "records" / f"{tag_of(ens, trt)}.npz")
        n0 = mine["band__ratio__cnt"].shape[0]
        for rule, ro in (("band", "ratio"), ("band", "direct"), ("probe", "ratio"), ("probe", "direct")):
            rr = f"{trt}__{rule}_{ro}"
            same = np.array_equal(mine[f"{rule}__{ro}__cnt"], ref[f"{rr}__cnt"][:n0]) and \
                np.array_equal(mine[f"{rule}__{ro}__any"], ref[f"{rr}__any"][:n0])
            cl = "plain" if rule == "band" else "probe"
            same_th = float(mine[f"class_{cl}__value"]) == float(ref[f"{rr}__theta"])
            dmax = 0.0
            for t in fault_t:
                if t not in t_grid:
                    continue
                ti = t_grid.index(t)
                st = "static" if rule == "band" else "steady"
                for fn in e11_faults:
                    kp = f"det__{fn}__{ro}__{rule}__{st}__{t:g}__pf"
                    ka = f"det__{fn}__{ro}__{rule}__{st}__{t:g}__arr"
                    d = np.abs(mine[kp] - ref[f"{rr}__det_{fn}"][mine[ka], ti])
                    dmax = max(dmax, float(d.max()))
            ok &= bool(same and same_th and dmax == 0.0)
            n_ok += 1
            log.info("R0 %s %s/%s against E11 %s: counts %s, threshold %s, detection of E11's faults largest "
                     "difference %.3g", tag_of(ens, trt), rule, ro, rr, "equal" if same else "DIFFER",
                     "equal" if same_th else "DIFFERS", dmax)
    return n_ok, ok, []


def primary_rows(rows_c_by_trt, prim_det, t_last):
    """Per read-noise treatment: P1 cusum_probe minus probe (onset), window power at n = 10, checksum offset 0.3,
    t0 (the readouts coincide at t0); per read-noise treatment and readout P2 cusum_probe and P4 const_age minus
    the band, false-alarm rate at the last time point; on the ensemble no run has used; Holm over the ten."""
    out = []
    for trt in ("per_time", "per_inference"):
        if (trt, "P1") in prim_det:
            e_, lo, hi, p_ = prim_det[(trt, "P1")]
            out.append({"claim": "P1", "read_noise": trt, "readout": "both (equal at t0)",
                        "rule": "cusum_probe (onset) minus probe (onset)",
                        "quantity": "window power at n = 10, checksum_offset_0.3", "t_rel": 1.0, "diff": e_,
                        "diff_lo": lo, "diff_hi": hi, "p_bca": p_, "interval": "eval_only_thresholds_fixed"})
        for ro in READOUTS:
            for lab, rule in (("P2", "cusum_probe"), ("P4", "const_age")):
                r = [x for x in rows_c_by_trt.get(trt, []) if x["readout"] == ro and x["rule"] == rule
                     and x["metric"] == "fpr" and x["t_rel"] == t_last]
                if r:
                    out.append({"claim": lab, "read_noise": trt, "readout": ro, "rule": f"{rule} minus band",
                                "quantity": "false-alarm rate", "t_rel": t_last, "diff": r[0]["diff"],
                                "diff_lo": r[0]["diff_lo"], "diff_hi": r[0]["diff_hi"], "p_bca": r[0]["p_bca"],
                                "interval": r[0]["interval"]})
    if out:
        adj = holm(np.array([r["p_bca"] for r in out]))
        for r, a in zip(out, adj):
            r["p_holm"] = float(a)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E9.2")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()

    e9, e11, e92 = E9Config(), E11Config(), E92Config()
    dev = MODELS[E11_VARIANTS[0][1]]
    t_grid = list(t_grid_of(dev, e9))
    ensembles = [list(x) for x in ENSEMBLES]
    confs = list(CONFIGURATIONS)
    if args.smoke:
        t_grid = [1.0, 10.0, 1e2, 1e4, 1e6]
        e9 = dataclasses.replace(e9, n_mvm=300, n_boot=200, law_rows=40_000)
        e11 = dataclasses.replace(e11, n_group_cal=300, n_ref_mc=20_000, law_rows=40_000)
        e92 = dataclasses.replace(e92, n_cal=40, n_trials=100, fault_t=(1.0, 1e4), r2_arrays=12)
        ensembles = [["hermes1", ENSEMBLES[0][1], 12], ["hermes1_new", e92.smoke_branch, 12]]
    inputs = [ROOT / "experiments" / n for n in (
        "E9.2/E9_2_measured_rules.py", "E9.2/E9_2_config.py", "E9.2/E9_2_protocol.md", "E9.2/independent/e92_check.py",
        "E8.3/E8_3_rule_comparison.py", "E8.3/E8_3_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py",
        "E10/E10_detection_bound.py", "E10/E10_config.py", "E9/E9_measured_statistics.py", "E9/E9_config.py",
        "E3.2/E3_2_ratio_robustness.py", "E3.2/E3_2_config.py", "E3.1/E3_1_backtest_scale.py",
        "E3.1/E3_1_config.py", "E3/E3_config.py",
        "E3/E3_validity_domain_scan.py", "E1/E1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E9.2: input files missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = {"e9": json.loads(json.dumps(dataclasses.asdict(e9))), "e11": json.loads(json.dumps(dataclasses.asdict(e11))),
            "e92": json.loads(json.dumps(dataclasses.asdict(e92))), "t_grid": t_grid,
            "ensembles": ensembles,
            "configurations": json.loads(json.dumps(confs)), "rules": json.loads(json.dumps(RULES)),
            "faults": json.loads(json.dumps(FAULTS)), "smoke": args.smoke}
    prev = None
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        log = io_utils.get_logger("E9.2", ROOT / "logs" / "E9.2" / f"E9.2_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            diff = [k_ for k_ in h0 if prev["input_sha256"].get(k_) != h0[k_]]
            log.info("E9.2 run %s: resume refused; differs from config.json: %s", runstamp,
                     ", ".join((["plan"] if prev["plan"] != plan else []) + diff))
            return 1
        log.info("E9.2 run %s resumed", runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp="E9.2", suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger("E9.2", paths.logs / f"E9.2_{runstamp}.log")
        log.info("E9.2 run %s starting (smoke=%s, %d configurations, %d rules, %d readouts, %d faults)", runstamp,
                 args.smoke, len(confs), len(RULES), len(READOUTS), len(FAULTS))
        snap = io_utils.config_snapshot(e92, vars(args), {"runstamp": runstamp, "plan": plan,
                                                          "pcm_drift_version": pcm_drift.__version__,
                                                          "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t_start = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "records").mkdir(exist_ok=True)
    lw = None
    for ci_, (ens_i, trt) in enumerate(confs):
        tag = tag_of(ensembles[ens_i][0], trt)
        part = run_dir / "partial" / f"{tag}.json"
        if part.exists():
            log.info("config %s: kept from an earlier segment", tag)
            continue
        if lw is None:
            tl = time.perf_counter()
            lw = build_laws(0, E11_VARIANTS[0], e9, e11, t_grid)       # E11's laws of hermes1
            log.info("laws of %s built (%.1f s)", E11_VARIANTS[0][5], time.perf_counter() - tl)
        rows_f, rows_c, det_rows, det_c, cal_rows, records, ok = run_configuration(
            ci_, ens_i, trt, e9, e11, e92, lw, t_grid, ensembles, log)
        prim = {}
        if ens_i == e92.primary_ensemble:
            w_ev = records["w_eval"].astype(np.float64)
            dr = {tuple(k_[5:].split("__")): v_ for k_, v_ in records.items() if k_.startswith("det__")}
            ka = ("checksum_offset_0.3", "direct", "cusum_probe", "onset", "1")
            kb = ("checksum_offset_0.3", "direct", "probe", "onset", "1")
            if ka + ("wf10",) in dr:
                prim["P1"] = det_contrast(dr, ka, kb, "wf10", w_ev, ensembles[ens_i][2], e9)
        tmp_npz = run_dir / "records" / f"{tag}.tmp.npz"
        np.savez_compressed(tmp_npz, **records)
        tmp_npz.replace(run_dir / "records" / f"{tag}.npz")
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fpr": rows_f, "contrasts": rows_c, "detection": det_rows, "det_contrasts": det_c,
                                   "cal": cal_rows, "ok": ok, "primary_det": prim}), encoding="utf-8")
        tmp.replace(part)

    agg = {k_: [] for k_ in ("fpr", "contrasts", "detection", "det_contrasts", "cal")}
    oks, prim_c, prim_det = [], {}, {}
    for ci_, (ens_i, trt) in enumerate(confs):
        d = json.loads((run_dir / "partial" / f"{tag_of(ensembles[ens_i][0], trt)}.json").read_text(encoding="utf-8"))
        for k_ in agg:
            agg[k_] += d[k_]
        oks.append(d["ok"])
        if ens_i == e92.primary_ensemble:
            prim_c[trt] = d["contrasts"]
            if "P1" in d["primary_det"]:
                prim_det[(trt, "P1")] = tuple(d["primary_det"]["P1"])
    prim = primary_rows(prim_c, prim_det, t_grid[-1])
    ok_prim = len(prim) == 10 and all(np.isfinite(r["p_bca"]) and np.isfinite(r["diff"]) for r in prim)
    for name in ("fpr", "contrasts", "detection", "det_contrasts"):
        write_csv(run_dir / f"{name}.csv", agg[name])
    write_csv(run_dir / "calibration.csv", agg["cal"])
    write_csv(run_dir / "primary.csv", prim)
    log.info("written: fpr.csv (%d rows), contrasts.csv (%d), detection.csv (%d), det_contrasts.csv (%d), "
             "calibration.csv (%d), primary.csv (%d)", len(agg["fpr"]), len(agg["contrasts"]), len(agg["detection"]),
             len(agg["det_contrasts"]), len(agg["cal"]), len(prim))
    by = {}
    for r in agg["fpr"]:
        by.setdefault((r["rule"], r["readout"]), {}).setdefault((r["ensemble"], r["read_noise"]), []).append(r)
    for (name, ro), per in by.items():
        ok_s = [s_ for s_, rs in per.items() if max(x["fpr_hi"] for x in rs) <= e9.fpr_budget_ucb]
        last = {s_: [x for x in rs if x["t_rel"] == t_grid[-1]][0]["fpr"] for s_, rs in per.items()}
        log.info("budget criterion, %s / %s (largest upper bound over t <= %.3f): %s; rate at the last time point %s",
                 name, ro, e9.fpr_budget_ucb, ", ".join(f"{s_[0]}/{s_[1]}" for s_ in ok_s) or "none",
                 ", ".join(f"{s_[0]}/{s_[1]}: {v_:.4f}" for s_, v_ in last.items()))
    for r in prim:
        log.info("primary claim %s, %s, %s, %s, t/t0 %g: %s %+.5f [%+.5f, %+.5f], p %.4f, Holm %.4f (%s)", r["claim"],
                 r["read_noise"], r["readout"], r["rule"], r["t_rel"], r["quantity"], r["diff"], r["diff_lo"],
                 r["diff_hi"], r["p_bca"], r["p_holm"], r["interval"])
    log.info("primary claims: %d of 10 present with finite values: %s", len(prim), "PASS" if ok_prim else "FAIL")
    ok_exact = all(o["exact"] for o in oks)
    ok_win = all(o["window"] for o in oks)
    ok_grid = all(o["cusum_grid"] for o in oks)
    ok_id = all(o["identities"] for o in oks)
    ok_x = all(o["inputs"] for o in oks)
    log.info("R2 stored cells exact at every rule's threshold, every replicate threshold inside the cells and the h "
             "grid, the interpolated CUSUM counts within %.2f of direct runs (largest %.4f): %s", e92.r2_tol,
             max(o["cusum_grid_max"] for o in oks), "PASS" if (ok_exact and ok_win and ok_grid) else "FAIL")
    log.info("R1 inputs regenerated for the offsets equal to E11's (x-bar P from the probe statistic): %s",
             "PASS" if ok_x else "FAIL")
    log.info("R0 identities at t0 (const_t0 = const_age = band, the CUSUM rules with k = %g, both readouts of every "
             "rule with a t0 threshold, s(t0) = 1): %s", e92.cusum_k, "PASS" if ok_id else "FAIL")
    ok_r0 = ok_id
    if args.smoke:
        log.info("R0 reproduction of E11: not applicable to a smoke run")
    else:
        e11_faults = [f for f, k, _ in FAULTS if k == "e11"]
        n_r0, ok_rep, miss = reproduce(run_dir, e92, e11_faults, t_grid, e92.fault_t, ensembles, log)
        if miss:
            log.info("R0 reproduction: NOT RUN (records not found: %s)", ", ".join(miss))
        log.info("R0 reproduction of E11 (%d comparisons): %s", n_r0,
                 ("PASS" if ok_rep else "FAIL") if n_r0 else "NOT RUN")
        ok_r0 &= ok_rep and n_r0 > 0 and not miss
    h1 = file_hashes(inputs)
    ok_in = h1 == (h0 if prev is None else prev["input_sha256"])
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E9.2 run %s complete in %.1f s; every number above traces to %s", runstamp,
             time.perf_counter() - t_start, run_dir)
    return 0 if (ok_exact and ok_win and ok_grid and ok_in and ok_r0 and ok_prim and ok_x) else 1


if __name__ == "__main__":
    sys.exit(main())
