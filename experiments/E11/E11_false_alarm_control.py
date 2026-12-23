#!/usr/bin/env python3
"""E11: false-alarm control under measurement-fitted PCM statistics.

E9 shows that under the measured statistics the band keeps the false-alarm
rate within budget with the direct readout but not with the ratio readout,
whose scale s = G_ref(t0) / G_ref(t) comes from one drifting reference cell,
and that the alarms concentrate in few groups: with nonnegative inputs every
group residual has the mean E[x] sum_i D_i, fixed within a read state. Here
the arrays of E9 (and a fresh ensemble of the main model) are checked with
rules that target these two causes:

  - the check before the ratio scaling (a digital compensation path);
  - K reference cells for the ratio scale (an analog compensation path);
  - a threshold from the scale mixture of s and the t0 law of the direct
    statistic, for the band and for the reference and probe statistics;
  - a band normalized by the input energy ||x||_2 of each inference;
  - a band per group, scaled by the quantile of the group's residuals at a
    separate t0 read;
  - a band on the residual minus its mean predicted from the weights;
  - a band on the residual minus its prediction from row defects measured at
    t0 (one read of every row, stored digitally) and the drift law;
  - a band on the residual minus mean(x) times the residual of an all-ones
    probe input, which removes the group mean, and the probe combined with
    the t0 prediction;
  - the checksum computed digitally from the weights.

Every rule is calibrated at t0 on the calibration ensemble, with read noise
drawn once per time point and drawn anew for every inference. For each rule I
report the false-alarm rate and the array alarm rate with two-stage BCa
intervals, the spread over groups and arrays, the paired differences against
the ratio and the direct band, the detection rates of four faults (also at a
matched false-alarm rate, and as latencies), the laws against simulation, the
primary claims with a Holm adjustment, and the overhead.

Run from the project root:

    python experiments/E11/E11_false_alarm_control.py              (full run)
    python experiments/E11/E11_false_alarm_control.py --smoke      (pipeline check)
    python experiments/E11/E11_false_alarm_control.py --resume results/E11/<runstamp>

Outputs per run: results/E11/<runstamp>/{config.json, fpr.csv, contrasts.csv,
detection.csv, laws.csv, calibration.csv, primary.csv, overhead.csv,
records/<variant>.npz, partial/<variant>.json}, logs/E11/E11_<runstamp>.log.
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
from statistics import NormalDist  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.measured_model import MeasuredLaw  # noqa: E402
from E3_1_backtest_scale import (above_from_hist, bca_interval, binom_tail, edges_of,  # noqa: E402
                                 percentile_interval, quantile_from_hist, spreads)
from E9_config import E9Config  # noqa: E402
from E9_measured_statistics import build, counts_at, group_defect, streams, t_grid_of, window_top  # noqa: E402
from E10_config import E10Config  # noqa: E402
from E10_detection_bound import Measured, Tables, var_parts  # noqa: E402
from E11_config import READS, RULES, VARIANTS, E11Config  # noqa: E402

KS = (1, 2, 4, 8, 16, 32)
CLASS = {"band": "plain", "mixq": "plain", "innorm": "innorm", "group": "group", "mean": "mean", "ref": "ref",
         "mixq_ref": "ref", "probe": "probe", "mixq_probe": "probe", "refprobe": "refprobe",
         "mixq_refprobe": "refprobe", "digital": "digital"}
CLASS_RULE = {"plain": "band_direct", "innorm": "innorm_direct", "group": "group_direct", "mean": "mean_direct",
              "ref": "ref_direct", "probe": "probe_direct", "refprobe": "refprobe_direct",
              "digital": "digital_direct"}
MIX_CLASS = {"mixq": "plain", "mixq_ref": "ref", "mixq_probe": "probe", "mixq_refprobe": "refprobe"}
STAT = {"band": "base", "mixq": "base", "innorm": "base", "group": "base", "mean": "mean", "ref": "ref",
        "mixq_ref": "ref", "probe": "probe", "mixq_probe": "probe", "refprobe": "refprobe",
        "mixq_refprobe": "refprobe", "digital": "digital"}
METRICS = ("fpr", "alarm")
CHECKSUM_FAULTS = ("checksum_column_open", "checksum_device_stuck")   # not seen by the digital checksum


# ---------------------------------------------------------------------------
# laws
# ---------------------------------------------------------------------------

def bca_p(boot, est, jackknives):
    """Two-sided p value of a difference by inverting its BCa interval at 0 (twice the one-sided level
    at which a BCa endpoint reaches 0), with the bias and acceleration of bca_interval; at least 1/B."""
    nd = NormalDist()
    B = len(boot)
    frac = (np.sum(boot < est) + 0.5 * np.sum(boot == est)) / B
    z0 = nd.inv_cdf(min(max(frac, 0.5 / B), 1.0 - 0.5 / B))
    num, den = 0.0, 0.0
    for jk in jackknives:
        n = len(jk)
        u = (n - 1) * (jk.mean() - jk)
        num += float((u ** 3).sum()) / n ** 3
        den += float((u ** 2).sum()) / n ** 2
    acc = num / (6.0 * den ** 1.5) if den > 0 else 0.0
    p0 = (np.sum(boot < 0.0) + 0.5 * np.sum(boot == 0.0)) / B
    w = nd.inv_cdf(min(max(p0, 0.5 / B), 1.0 - 0.5 / B)) - z0
    if 1.0 + acc * w <= 0.0:
        return 1.0 / B
    lev = nd.cdf(w / (1.0 + acc * w) - z0)
    return float(min(max(2.0 * min(lev, 1.0 - lev), 1.0 / B), 1.0))


def reference_mc(dev, e9, e11, vi, t_grid):
    """E[s_K^2] (and standard errors) for nested sets of K reference cells and the samples of s_1, by
    Monte Carlo: programming, drift and a read at t0 and at t (independent draws) of every cell."""
    rng = np.random.default_rng(np.random.SeedSequence([e11.law_seed_ref, vi]))
    n, kk = e11.n_ref_mc, e11.k_max
    g = np.full((n, kk), e9.g_ref)
    gp = dev.program(g, rng.standard_normal((n, kk)))
    nu = dev.drift_nu(g, rng.standard_normal((n, kk)))
    c0 = np.cumsum(dev.read(gp, gp, 1.0, rng.standard_normal((n, kk))), axis=1)
    es2 = {K: [] for K in KS if K <= kk}
    se = {K: [] for K in KS if K <= kk}
    s1 = []
    for t in t_grid:
        if t <= 1.0:
            for K in es2:
                es2[K].append(1.0)
                se[K].append(0.0)
            s1.append(np.ones(n))
            continue
        ct = np.cumsum(dev.read(gp, dev.drifted(gp, nu, t), t, rng.standard_normal((n, kk))), axis=1)
        for K in es2:
            s2 = (c0[:, K - 1] / ct[:, K - 1]) ** 2
            es2[K].append(float(s2.mean()))
            se[K].append(float(s2.std(ddof=1) / math.sqrt(n)))
        s1.append(c0[:, 0] / ct[:, 0])
    return es2, se, s1


def mixture_factors(z0_sorted, rho_dir, s1, e11):
    """c(t): the threshold factor at which the scale mixture of s and the t0 law of the direct
    statistic |z| / theta has the t0 exceedance rate: mean_s G0(c / (s rho_dir(t))) = G0(1)."""
    n = len(z0_sorted)

    def surv(y):
        return 1.0 - np.searchsorted(z0_sorted, y, side="right") / n

    target = float(surv(np.array([1.0]))[0])
    out = [1.0]
    for ti in range(1, len(rho_dir)):
        s = s1[ti]
        lo, hi = math.log(e11.mix_c_lo), math.log(e11.mix_c_hi)
        for _ in range(e11.mix_steps):
            mid = 0.5 * (lo + hi)
            if float(np.mean(surv(math.exp(mid) / (s * rho_dir[ti])))) > target:
                lo = mid
            else:
                hi = mid
        out.append(math.exp(hi))
    return np.asarray(out), target


def law_rows(e9, m, c, n):
    rng = np.random.default_rng(np.random.SeedSequence([e9.law_seed, m, c, 11]))
    w = np.clip(rng.normal(0.0, e9.w_sigma, (n, m)), -1.0, 1.0)
    return w, np.clip((c / m) * w.sum(axis=1), -1.0, 1.0)


def prediction_laws(tab_rd, tab_off, e9, e11, m, c, t_grid):
    """Pooled spreads (direct readout) per t of the statistics that subtract a prediction or a probe,
    over weight rows: mean, ref, digital, and the probe and refprobe with read noise per inference."""
    lam = c / m
    R = e9.R
    w, U = law_rows(e9, m, c, e11.law_rows)
    v = tab_rd.v
    _, ve0 = tab_rd.at(1.0)
    var0 = var_parts(ve0, v, w, U, lam, 1, False)
    xbar2 = 0.25 + 1.0 / (12.0 * R)
    out = {k_: [] for k_ in ("mean", "ref", "digital", "probe_pi", "refprobe_pi")}
    for t in t_grid:
        h, ve = tab_rd.at(t)
        _, ve_off = tab_off.at(t)
        vt = var_parts(ve, v, w, U, lam, 1, False)
        v_off = var_parts(ve_off, v, w, U, lam, 1, False)
        vn = vt - v_off
        ct = var_parts(tab_rd.cov(t, 1.0, 0.0), v, w, U, lam, 1, False)
        vp = vt - ct ** 2 / var0
        mu = np.interp(U, v, h) - lam * np.interp(w, v, h).sum(axis=1)
        out["mean"].append(R / 3.0 * float(np.mean(vt)))
        out["ref"].append(R / 3.0 * float(np.mean(vp)))
        out["digital"].append(R / 3.0 * float(np.mean(var_parts(ve, v, w, U, lam, 1, True))))
        e_vn = float(np.mean(vn))
        out["probe_pi"].append((R - 1) / 12.0 * float(np.mean(v_off + mu ** 2)) + R / 3.0 * e_vn + xbar2 * R * e_vn)
        out["refprobe_pi"].append((R - 1) / 12.0 * float(np.mean(vp - vn)) + R / 3.0 * e_vn + xbar2 * R * e_vn)
    return {k_: np.sqrt(np.asarray(v_)) for k_, v_ in out.items()}


# ---------------------------------------------------------------------------
# one array
# ---------------------------------------------------------------------------

def array_stats(e9, e11, dev, g_min, m, c, a, branch, branch_x, t_grid, lw):
    """Per t: for every rule and read treatment the statistic u (N x K) and its factor b (scalar,
    N x 1 or 1 x K), the statistic of group 0 under every fault (N,), and the ratio scales."""
    R, C, K = e9.R, e9.C, e9.C // m
    lam = c / m
    rd, rr, ri, rin = streams(e9, branch, m, c, a)
    W = np.clip(streams(e9, branch, m, c, a)[0].normal(0.0, e9.w_sigma, (R, C)), -1.0, 1.0)
    arr = build(e9, dev, g_min, m, c, rd, rin, e9.n_mvm)
    w3 = W.reshape(R, K, m)
    U2 = np.clip(lam * w3.sum(axis=2), -1.0, 1.0)
    r_dev, r_meas, r_gin, r_rread, r_probe, r_gread, r_dig = [
        np.random.default_rng(s) for s in np.random.SeedSequence([e11.seed_base, branch_x, m, c, a]).spawn(7)]
    kx = e11.k_max - 1
    g_ref = np.full(kx, e9.g_ref)
    gr_x = dev.program(g_ref, r_dev.standard_normal(kx))
    nur_x = dev.drift_nu(g_ref, r_dev.standard_normal(kx))
    ep, en = r_meas.standard_normal((2,) + arr["gp"].shape)
    D_hat = group_defect(dev.read(arr["gp"], arr["gp"], 1.0, ep) - dev.read(arr["gn"], arr["gn"], 1.0, en), m, c, C)
    Xg = r_gin.random((e11.n_group_cal, R))
    X = arr["X"]
    nx = np.sqrt((X * X).sum(axis=1, keepdims=True) / (R / 3.0))
    tg_ck = g_min + (1.0 - g_min) * max(float(U2[0, 0]), 0.0)    # targets of the two stuck devices (row 0)
    tg_dt = g_min + (1.0 - g_min) * max(float(w3[0, 0, 0]), 0.0)
    s_ck = 1.0 if tg_ck - g_min < 1.0 - tg_ck else g_min          # stuck at the farther of g_min and g_max
    s_dt = 1.0 if tg_dt - g_min < 1.0 - tg_dt else g_min
    xbar = X.mean(axis=1, keepdims=True)
    XX = X * X
    v = lw["v"]
    var0 = var_parts(lw["ve"][0], v, w3, U2, lam, 1, False)
    mu0 = np.interp(U2, v, lw["h"][0]) - lam * np.interp(w3, v, lw["h"][0]).sum(axis=2)
    g0_read = G0x = None
    theta_g = {}
    for ti, t in enumerate(t_grid):
        Gp = dev.drifted(arr["gp"], arr["nup"], t)
        Gn = dev.drifted(arr["gn"], arr["nun"], t)
        L_off = Gp - Gn
        D_off = group_defect(L_off, m, c, C)
        r_off = X @ D_off
        e_p, e_n = rr.standard_normal((2,) + Gp.shape)
        Gp_rd = dev.read(arr["gp"], Gp, t, e_p)
        Gn_rd = dev.read(arr["gn"], Gn, t, e_n)
        L = Gp_rd - Gn_rd
        D = group_defect(L, m, c, C)
        r_pt = X @ D
        F = float(dev.read_factor(t))
        vp_ = (np.abs(Gp) * dev.q_read(arr["gp"]) * F) ** 2
        vn_ = (np.abs(Gn) * dev.q_read(arr["gn"]) * F) ** 2
        vc = vp_ + vn_
        Vn_data = lam ** 2 * vc[:, :C].reshape(-1, K, m).sum(axis=2)
        Vn = vc[:, C:] + Vn_data
        z = ri.standard_normal(r_off.shape)
        r_pi = r_off + np.sqrt(XX @ Vn) * z                       # E9's per-inference residual
        corr = np.sqrt(np.where(XX @ Vn > 0, (XX @ Vn_data) / np.where(XX @ Vn > 0, XX @ Vn, 1.0), 0.0))
        z_d = corr * z + np.sqrt(1.0 - corr ** 2) * r_dig.standard_normal(z.shape)   # digital part's read noise
        Gr_drift = dev.drifted(np.array(arr["gr"]), np.array(arr["nur"]), t)
        er = rr.standard_normal()
        gr_read = float(dev.read(np.array(arr["gr"]), Gr_drift, t, er))
        Gx = dev.read(gr_x, dev.drifted(gr_x, nur_x, t), t, r_rread.standard_normal(kx))
        zp = r_probe.standard_normal(K)                            # probe read noise, per inference
        if ti == 0:
            g0_read, G0x = gr_read, Gx
            eg_p, eg_n = r_gread.standard_normal((2,) + Gp.shape)  # a separate t0 read for theta_g
            Dg = group_defect(dev.read(arr["gp"], Gp, t, eg_p) - dev.read(arr["gn"], Gn, t, eg_n), m, c, C)
            theta_g["per_time"] = np.quantile(np.abs(Xg @ Dg), 1.0 - e11.fpr0, axis=0)
            zg = r_gread.standard_normal((e11.n_group_cal, K))
            rg = Xg @ D_off + np.sqrt((Xg * Xg) @ Vn) * zg
            theta_g["per_inference"] = np.quantile(np.abs(rg), 1.0 - e11.fpr0, axis=0)
        scale = {k_: (g0_read + G0x[: k_ - 1].sum()) / (gr_read + Gx[: k_ - 1].sum()) for k_ in KS
                 if k_ <= e11.k_max}
        scale[0] = 1.0
        h = lw["h"][ti]
        hw = lam * np.interp(w3, v, h).sum(axis=2)
        mu = np.interp(U2, v, h) - hw
        beta = var_parts(lw["cov"][ti], v, w3, U2, lam, 1, False) / var0
        pred = mu + beta * (D_hat - mu0)
        Xmu, Xp = X @ mu, X @ pred
        psum = pred.sum(axis=0, keepdims=True)
        dsum_data = lam * L[:, :C].reshape(-1, K, m).sum(axis=2)
        dsum_data_off = lam * L_off[:, :C].reshape(-1, K, m).sum(axis=2)
        res = {"per_time": r_pt, "per_inference": r_pi}
        probe = {"per_time": D.sum(axis=0, keepdims=True),
                 "per_inference": D_off.sum(axis=0, keepdims=True) + np.sqrt(Vn.sum(axis=0, keepdims=True)) * zp}
        digital = {"per_time": X @ (hw - dsum_data),
                   "per_inference": X @ (hw - dsum_data_off) + np.sqrt(XX @ Vn_data) * z_d}
        # faults of group 0: change of the row defects (per time), of the noise-free row defects and of
        # the read variance (per inference), of the digital-checksum defects
        fdef = {}
        d0 = np.zeros(R)
        fdef["checksum_column_open"] = (-L[:, C], -L_off[:, C], -vc[:, C], d0, d0, d0)
        fdef["data_column_open"] = (lam * L[:, 0], lam * L_off[:, 0], -lam ** 2 * vc[:, 0],
                                    lam * L[:, 0], lam * L_off[:, 0], -lam ** 2 * vc[:, 0])
        e0 = np.zeros(R)
        dpt, doff, dv = e0.copy(), e0.copy(), e0.copy()
        dpt[0], doff[0], dv[0] = s_ck - Gp_rd[0, C], s_ck - Gp[0, C], -vp_[0, C]
        fdef["checksum_device_stuck"] = (dpt, doff, dv, d0, d0, d0)
        dpt, doff, dv = e0.copy(), e0.copy(), e0.copy()
        dpt[0], doff[0], dv[0] = -lam * (s_dt - Gp_rd[0, 0]), -lam * (s_dt - Gp[0, 0]), -lam ** 2 * vp_[0, 0]
        fdef["data_device_stuck"] = (dpt, doff, dv, dpt, doff, dv)
        f_res, f_probe, f_dig = {}, {}, {}
        for f_ in e11.faults:
            a_pt, a_off, a_v, g_pt, g_off, g_v = fdef[f_]
            f_res[(f_, "per_time")] = r_pt[:, 0] + X @ a_pt
            f_res[(f_, "per_inference")] = X @ (D_off[:, 0] + a_off) + np.sqrt(XX @ (Vn[:, 0] + a_v)) * z[:, 0]
            f_probe[(f_, "per_time")] = probe["per_time"][0, 0] + a_pt.sum()
            f_probe[(f_, "per_inference")] = (D_off[:, 0] + a_off).sum() + math.sqrt((Vn[:, 0] + a_v).sum()) * zp[0]
            f_dig[(f_, "per_time")] = digital["per_time"][:, 0] + X @ g_pt
            f_dig[(f_, "per_inference")] = X @ (hw[:, 0] - dsum_data_off[:, 0] + g_off) + \
                np.sqrt(XX @ (Vn_data[:, 0] + g_v)) * z_d[:, 0]
        out, outf = {}, {}
        for trt in READS:
            r_ = res[trt]
            base = {"base": r_, "mean": r_ - Xmu, "ref": r_ - Xp, "probe": r_ - xbar * probe[trt],
                    "refprobe": r_ - Xp - xbar * (probe[trt] - psum), "digital": digital[trt]}
            fb_ = {}
            for f_ in e11.faults:
                rf = f_res[(f_, trt)]
                pf = f_probe[(f_, trt)]
                fb_[f_] = {"base": rf, "mean": rf - Xmu[:, 0], "ref": rf - Xp[:, 0],
                           "probe": rf - xbar[:, 0] * pf, "refprobe": rf - Xp[:, 0] - xbar[:, 0] * (pf - psum[0, 0]),
                           "digital": f_dig[(f_, trt)]}
            for name, ro, nk, kind in RULES:
                sc = scale[nk] if ro == "ratio" else 1.0
                bf = lw["base"][(name, trt)][ti]
                if kind == "innorm":
                    b, b0 = bf * nx, bf * nx[:, 0]
                elif kind == "group":
                    b, b0 = bf * theta_g[trt][None, :], bf * theta_g[trt][0]
                else:
                    b = b0 = bf
                key = STAT[kind]
                out[(name, trt)] = (sc * base[key], b)
                outf[(name, trt)] = ({f_: sc * fb_[f_][key] for f_ in e11.faults}, b0)
        yield ti, out, outf, scale


# ---------------------------------------------------------------------------
# one variant
# ---------------------------------------------------------------------------

def build_laws(vi, variant, e9, e11, t_grid):
    vname, dname, g_min, n_eval, branch, lname = variant
    m, c = e11.m, e11.c
    dev_l = MODELS[lname]
    law = MeasuredLaw(dev_l, g_min, e9.w_sigma, e9.R, e9.g_ref, e9.law_rows, e9.law_seed, read_noise=True)
    sig_d = law.sigma_r(m, c, t_grid, False)
    sig_r = law.sigma_r(m, c, t_grid, True)
    es2_q = np.array([law.es2(t) for t in t_grid])
    es2_mc, es2_se, s1_mc = reference_mc(dev_l, e9, e11, vi, t_grid)
    e10 = E10Config()
    tab_rd = Tables(Measured(dev_l, g_min, e10, read=True), e10)
    tab_off = Tables(Measured(dev_l, g_min, e10, read=False), e10)
    pl = prediction_laws(tab_rd, tab_off, e9, e11, m, c, t_grid)
    pf = math.sqrt((e9.R - 1) / (4.0 * e9.R))

    def norm(x):
        x = np.asarray(x, float)
        return x / x[0]

    sig0 = {}       # absolute law spread per (kind family, readout, read treatment), direct at t0
    for trt in READS:
        sig0[("band", trt)] = sig_d
        sig0[("mean", trt)] = pl["mean"]
        sig0[("ref", trt)] = pl["ref"]
        sig0[("digital", trt)] = pl["digital"]
    sig0[("probe", "per_time")] = sig_d * pf
    sig0[("probe", "per_inference")] = pl["probe_pi"]
    sig0[("refprobe", "per_time")] = pl["ref"] * pf
    sig0[("refprobe", "per_inference")] = pl["refprobe_pi"]
    rho_dir = {k_: norm(v_) for k_, v_ in sig0.items()}
    lw = {"v": tab_rd.v, "h": [tab_rd.at(t)[0] for t in t_grid], "ve": [tab_rd.at(t)[1] for t in t_grid],
          "cov": [tab_rd.cov(t, 1.0, 0.0) for t in t_grid], "base": {}, "sig_abs": {},
          "es2_q": es2_q, "es2_mc": es2_mc, "es2_se": es2_se, "s1_mc": s1_mc, "rho_dir": rho_dir,
          "sig_d": sig_d, "sig_r": sig_r}
    fam = {"band": "band", "innorm": "band", "group": "band", "mean": "mean", "ref": "ref", "probe": "probe",
           "refprobe": "refprobe", "digital": "digital"}
    for trt in READS:
        for name, ro, nk, kind in RULES:
            if kind in MIX_CLASS:
                lw["base"][(name, trt)] = np.ones(len(t_grid))    # c(t0) = 1; c(t) set after the calibration
                continue
            if kind == "band" and ro == "direct":
                b = norm(sig_d)
                s_abs = sig_d
            elif kind == "band" and nk == 1:
                b = norm(sig_r)                                   # E9's ratio law (quadrature)
                s_abs = sig_r
            elif kind == "band":
                s_abs = sig_d * np.sqrt(np.asarray(es2_mc[nk]))
                b = norm(s_abs)
            else:
                s_abs = sig0[(fam[kind], trt)] * (np.sqrt(es2_q) if ro == "ratio" else 1.0)
                b = norm(s_abs)
            lw["base"][(name, trt)] = b
            lw["sig_abs"][(name, trt)] = s_abs
    return lw


def calibrate(vi, variant, e9, e11, t_grid, lw, edges):
    """Thresholds per class and read treatment from the calibration ensemble at t0, their stored
    histograms, and the sorted t0 statistics of the classes that feed a mixture threshold."""
    vname, dname, g_min, n_eval, branch, lname = variant
    dev = MODELS[dname]
    theta, hcal, z0 = {}, {}, {}
    for trt in READS:                                             # one pass per read treatment
        cal = {cl: [] for cl in CLASS_RULE}
        for a in range(e11.n_cal):
            for ti, out, outf, scale in array_stats(e9, e11, dev, g_min, e11.m, e11.c, a, e9.branch_cal,
                                                    e11.branch_extra_cal, t_grid[:1], lw):
                for cl, rn in CLASS_RULE.items():
                    u, b = out[(rn, trt)]
                    cal[cl].append(np.abs(u) if np.ndim(b) == 0 and b == 1.0 else np.abs(u / b))
        for cl in CLASS_RULE:
            k_ = (cl, trt)
            theta[k_] = float(np.quantile(np.concatenate([x.ravel() for x in cal[cl]]), 1.0 - e11.fpr0))
            hcal[k_] = np.stack([np.bincount(np.searchsorted(theta[k_] * edges, x.ravel(), side="left"),
                                             minlength=len(edges) + 1) for x in cal[cl]]).astype(np.int32)
            if cl in MIX_CLASS.values():
                z0[k_] = np.sort(np.concatenate([x.ravel() for x in cal[cl]]) / theta[k_])
        del cal
    return theta, hcal, z0


def run_variant(vi, variant, e9, e11, log):
    tc = time.perf_counter()
    vname, dname, g_min, n_eval, branch, lname = variant
    m, c = e11.m, e11.c
    dev = MODELS[dname]
    t_grid = t_grid_of(dev, e9)
    T, K, N = len(t_grid), e9.C // m, e9.n_mvm
    n_cal = e11.n_cal
    edges = edges_of(e9)
    log_e = np.log(edges)
    mid = e9.hist_bins // 2
    branch_x = e11.branch_extra_eval + (branch - e9.branch_eval)
    combos = [(r[0], trt) for trt in READS for r in RULES]
    kinds = {r[0]: r for r in RULES}

    lw = build_laws(vi, variant, e9, e11, t_grid)
    theta, hcal, z0 = calibrate(vi, variant, e9, e11, t_grid, lw, edges)
    mix_target = {}
    for trt in READS:
        for name, ro, nk, kind in RULES:
            if kind in MIX_CLASS:
                cl = MIX_CLASS[kind]
                fam = {"plain": "band", "ref": "ref", "probe": "probe", "refprobe": "refprobe"}[cl]
                cf, tgt = mixture_factors(z0[(cl, trt)], lw["rho_dir"][(fam, trt)], lw["s1_mc"], e11)
                lw["base"][(name, trt)] = cf
                mix_target[(name, trt)] = tgt
    del z0

    # bootstrap stage 1, calibration jackknife, windows of stored cells per class and read treatment
    brng = np.random.default_rng(np.random.SeedSequence([e11.seed_base, e11.branch_bootstrap, vi]))
    wc_all = np.stack([np.bincount(brng.integers(0, n_cal, n_cal), minlength=n_cal) for _ in range(e9.n_boot)])
    we_all = np.stack([np.bincount(brng.integers(0, n_eval, n_eval), minlength=n_eval)
                       for _ in range(e9.n_boot)]).astype(np.float64)
    q_star, q_jk, win, used = {}, {}, {}, {}
    for k_, h in hcal.items():
        q_star[k_] = np.array([quantile_from_hist(w @ h, log_e, 1.0 - e11.fpr0) for w in wc_all])
        tot = h.sum(axis=0)
        q_jk[k_] = np.array([quantile_from_hist(tot - h[j], log_e, 1.0 - e11.fpr0) for j in range(n_cal)])
        qa = np.concatenate([q_star[k_], q_jk[k_], [1.0]])
        used[k_] = (float(qa.min()), float(qa.max()))
        lo = min(e9.window_lo, used[k_][0])
        hi = max(e9.window_hi, used[k_][1])
        j_lo = max(int(np.searchsorted(log_e, np.log(lo), side="left")) - 1, 1)
        j_hi = min(int(np.searchsorted(log_e, np.log(hi), side="left")), len(log_e) - 2)
        win[k_] = (j_lo, j_hi)

    # evaluation ensemble
    rec = {}
    nb = len(edges) + 1
    pool0 = {cb: np.zeros((T, nb)) for cb in combos}                       # fault-free, every group
    poolf = {(cb, f_): np.zeros((T, nb)) for cb in combos for f_ in e11.faults}   # group 0 under the fault
    for cb in combos:
        cl = CLASS[kinds[cb[0]][3]]
        j_lo, j_hi = win[(cl, cb[1])]
        nw = j_hi - j_lo + 2
        rec[cb] = {"s1": np.zeros((n_eval, T, K)), "s2": np.zeros((n_eval, T, K)),
                   "cnt": np.zeros((n_eval, T, K), np.int32), "any": np.zeros((n_eval, T), np.int32),
                   "hb": np.zeros((n_eval, T, nw), np.int32), "hb_above": np.zeros((n_eval, T), np.int32),
                   "mb": np.zeros((n_eval, T, nw), np.int32), "mb_above": np.zeros((n_eval, T), np.int32),
                   **{"det_" + f_: np.zeros((n_eval, T)) for f_ in e11.faults}}
    scales = np.zeros((n_eval, T, len(KS)))
    for a in range(n_eval):
        for ti, out, outf, scale in array_stats(e9, e11, dev, g_min, m, c, a, branch, branch_x, t_grid, lw):
            scales[a, ti] = [scale[k_] for k_ in KS]
            for cb in combos:
                name, trt = cb
                cl = CLASS[kinds[name][3]]
                th = theta[(cl, trt)]
                u, b = out[cb]
                if np.ndim(b) == 0:                               # threshold theta b on |u|
                    fb = th * b
                    st = np.abs(u)
                    zs = u / b
                else:                                             # threshold theta on |u / b|
                    fb = th
                    zs = u / b
                    st = np.abs(zs)
                thr = fb * edges
                ex = st > fb
                R_ = rec[cb]
                R_["cnt"][a, ti] = ex.sum(axis=0)
                R_["any"][a, ti] = ex.any(axis=1).sum()
                R_["s1"][a, ti] = zs.sum(axis=0)
                R_["s2"][a, ti] = (zs * zs).sum(axis=0)
                j_lo, j_hi = win[(cl, trt)]
                full = np.bincount(np.searchsorted(thr, st.ravel(), side="left"), minlength=nb)
                R_["hb"][a, ti], R_["hb_above"][a, ti] = full[j_lo:j_hi + 2], full[j_hi + 2:].sum()
                fm = np.bincount(np.searchsorted(thr, st.max(axis=1), side="left"), minlength=nb)
                R_["mb"][a, ti], R_["mb_above"][a, ti] = fm[j_lo:j_hi + 2], fm[j_hi + 2:].sum()
                pool0[cb][ti] += full
                uf, b0 = outf[cb]
                for f_ in e11.faults:
                    sf = np.abs(uf[f_] if np.ndim(b) == 0 else uf[f_] / b0)
                    R_["det_" + f_][a, ti] = float((sf > fb).mean())
                    poolf[(cb, f_)][ti] += np.bincount(np.searchsorted(thr, sf, side="left"), minlength=nb)

    # rates, intervals, spreads, detection
    rows_f, rows_c, rows_d, rows_l, cal_rows = [], [], [], [], []
    ok_exact, ok_win = True, True
    den = {"fpr": float(N * K), "alarm": float(N)}
    est, boot, jkc, jke = {}, {}, {}, {}
    records = {"t_rel": np.asarray(t_grid), "scales": scales, "w_cal": wc_all.astype(np.int16),
               "w_eval": we_all.astype(np.int16), "log_edges": log_e}
    ones = np.ones(T)
    for cb in combos:
        name, trt = cb
        _, ro, nk, kind = kinds[name]
        cl = CLASS[kind]
        kc = (cl, trt)
        R_ = rec[cb]
        j_lo, j_hi = win[kc]
        k1 = mid + 1 - j_lo
        ok_exact &= bool(np.array_equal(R_["hb_above"] + R_["hb"][..., k1:].sum(axis=-1), R_["cnt"].sum(axis=-1)))
        ok_exact &= bool(np.array_equal(R_["mb_above"] + R_["mb"][..., k1:].sum(axis=-1), R_["any"]))
        ok_win &= bool(edges[j_lo - 1] < used[kc][0] and used[kc][1] <= edges[j_hi + 1])
        tag = f"{trt}__{name}"
        for met, h, exact in (("fpr", "hb", R_["cnt"].sum(axis=-1)), ("alarm", "mb", R_["any"])):
            ctw = window_top(R_[h].astype(np.int64), R_[h + "_above"].astype(np.int64))
            fixed = exact.astype(np.float64)
            k = (cb, met)
            est[k] = fixed.sum(0) / (n_eval * den[met])
            cbs = counts_at(ctw, R_[h], log_e, j_lo, q_star[kc], ones)
            boot[k] = np.einsum("bn,bnt->bt", we_all, cbs) / (we_all.sum(1)[:, None] * den[met])
            cj = counts_at(ctw, R_[h], log_e, j_lo, q_jk[kc], ones)
            jkc[k] = cj.sum(axis=1) / (n_eval * den[met])
            jke[k] = (fixed.sum(0) - fixed) / ((n_eval - 1) * den[met])
            records[f"{tag}__{met}_boot"] = boot[k]
            records[f"{tag}__{met}_jk_cal"] = jkc[k]
            records[f"{tag}__{met}_jk_eval"] = jke[k]
        for k_, v_ in R_.items():
            records[f"{tag}__{k_}"] = v_
        base = lw["base"][cb]
        records[f"{tag}__theta"] = np.float64(theta[kc])
        records[f"{tag}__base_factor"] = np.asarray(base, float)
        records[f"{tag}__pool0"] = pool0[cb]
        for ti, t in enumerate(t_grid):
            row = {"variant": vname, "model": dname, "law_model": lname, "g_min": g_min, "m": m, "c": c,
                   "read": trt, "rule": name, "readout": ro, "ref_cells": nk, "kind": kind, "t_rel": t,
                   "t_s": dev.t0_s * t, "n_cal": n_cal, "n_eval": n_eval, "theta": theta[kc],
                   "base_factor": float(base[ti])}
            for met in METRICS:
                k = (cb, met)
                lo, hi = bca_interval(boot[k][:, ti], est[k][ti], [jkc[k][:, ti], jke[k][:, ti]], e9.ci_level)
                row[met], row[met + "_lo"], row[met + "_hi"] = float(est[k][ti]), lo, hi
                row[met + "_pct_lo"], row[met + "_pct_hi"] = percentile_interval(boot[k][:, ti], e9.ci_level)
            row.update(spreads(R_["cnt"][:, ti, :], R_["s1"][:, ti, :], R_["s2"][:, ti, :], R_["any"][:, ti], N))
            rows_f.append(row)
            g0 = R_["cnt"][:, ti, 0] / N                                   # group-0 false-alarm rate per array
            ctop0 = np.cumsum(pool0[cb][ti][::-1])[::-1]
            q_or = quantile_from_hist(pool0[cb][ti], log_e, 1.0 - e11.fpr0)
            inside = bool(edges[0] < q_or < edges[-1])
            for f_ in e11.faults:
                dv = R_["det_" + f_][:, ti]
                lo, hi = percentile_interval(we_all @ dv / we_all.sum(1), e9.ci_level)
                ex_a = dv - g0                                             # paired excess over the group-0 rate
                elo, ehi = percentile_interval(we_all @ ex_a / we_all.sum(1), e9.ci_level)
                hf = poolf[(cb, f_)][ti]
                ctf = np.cumsum(hf[::-1])[::-1]
                row_d = {"variant": vname, "read": trt, "rule": name, "fault": f_,
                         "applicable": int(not (kind == "digital" and f_ in CHECKSUM_FAULTS)),
                         "t_rel": t, "t_s": dev.t0_s * t,
                         "detection": float(dv.mean()), "detection_lo": lo, "detection_hi": hi,
                         "group0_fpr": float(g0.mean()), "excess": float(ex_a.mean()), "excess_lo": elo,
                         "excess_hi": ehi, "fpr": float(est[(cb, "fpr")][ti]),
                         "matched_factor": q_or, "matched_factor_inside": int(inside),
                         "detection_matched": float(above_from_hist(ctf, hf, log_e, q_or) / hf.sum()) if inside else "",
                         "fpr_matched": float(above_from_hist(ctop0, pool0[cb][ti], log_e, q_or) / pool0[cb][ti].sum())
                         if inside else ""}
                for n_ in e11.latency_n:
                    d_n = 1.0 - (1.0 - dv) ** n_
                    g_n = 1.0 - (1.0 - g0) ** n_
                    row_d[f"detected_within_{n_}"] = float(d_n.mean())
                    row_d[f"group0_alarm_within_{n_}"] = float(g_n.mean())
                    row_d[f"excess_within_{n_}"] = float((d_n - g_n).mean())
                rows_d.append(row_d)
            records[f"{tag}__poolf"] = np.stack([poolf[(cb, f_)] for f_ in e11.faults])

    # paired differences against the bases (shared bootstrap weights and jackknives), per read treatment
    for trt in READS:
        for base_rule in e11.contrast_bases:
            for name, ro, nk, kind in RULES:
                if name == base_rule:
                    continue
                for met in METRICS:
                    A, B = ((name, trt), met), ((base_rule, trt), met)
                    for ti, t in enumerate(t_grid):
                        d = float(est[A][ti] - est[B][ti])
                        bd = boot[A][:, ti] - boot[B][:, ti]
                        lo, hi = bca_interval(bd, d, [jkc[A][:, ti] - jkc[B][:, ti], jke[A][:, ti] - jke[B][:, ti]],
                                              e9.ci_level)
                        p_boot = bca_p(bd, d, [jkc[A][:, ti] - jkc[B][:, ti], jke[A][:, ti] - jke[B][:, ti]])
                        rows_c.append({"variant": vname, "read": trt, "rule": name, "base": base_rule, "metric": met,
                                       "t_rel": t, "t_s": dev.t0_s * t, "a": float(est[A][ti]),
                                       "b": float(est[B][ti]), "diff": d, "diff_lo": lo, "diff_hi": hi,
                                       "p_bca": p_boot})

    # laws against the evaluation ensemble, with the array jackknife of the simulated spread
    n_all = n_eval * N * K
    for cb in combos:
        name, trt = cb
        _, ro, nk, kind = kinds[name]
        if kind not in ("band", "mean", "ref", "probe", "refprobe", "digital"):
            continue
        base = lw["base"][cb]
        s_abs = lw["sig_abs"][cb]
        R_ = rec[cb]
        A1 = R_["s1"].sum(axis=2)
        A2 = R_["s2"].sum(axis=2)
        tol = e11.law_tol_probe if kind in ("probe", "refprobe") else e9.law_tol_rel
        sd_sim0 = None
        for ti, t in enumerate(t_grid):
            mu = A1[:, ti].sum() / n_all
            sd = math.sqrt(max(A2[:, ti].sum() / n_all - mu ** 2, 0.0))
            mu_j = (A1[:, ti].sum() - A1[:, ti]) / (n_all - N * K)
            sd_j = np.sqrt(np.maximum((A2[:, ti].sum() - A2[:, ti]) / (n_all - N * K) - mu_j ** 2, 0.0))
            se = math.sqrt((n_eval - 1) / n_eval * float(((sd_j - sd_j.mean()) ** 2).sum()))
            sd_sim = sd * base[ti]
            sd_sim0 = sd_sim if ti == 0 else sd_sim0
            rel = float(s_abs[ti] / sd_sim - 1.0)
            shape = float((s_abs[ti] / s_abs[0]) / (sd_sim / sd_sim0) - 1.0)    # theta is set at t0: rho decides
            rows_l.append({"variant": vname, "read": trt, "rule": name, "t_rel": t, "t_s": dev.t0_s * t,
                           "sigma_law": float(s_abs[ti]), "sigma_sim": float(sd_sim),
                           "sigma_sim_se": float(se * base[ti]), "mean_sim": float(mu * base[ti]),
                           "rms_sim": float(math.sqrt(A2[:, ti].sum() / n_all) * base[ti]), "rel_err": rel,
                           "shape_err": shape, "tolerance": tol, "flag": "LAW" if abs(rel) > tol else "",
                           "flag_shape": "SHAPE" if abs(shape) > tol else ""})
    for ti, t in enumerate(t_grid):
        row = {"variant": vname, "read": "", "rule": "reference_cells", "t_rel": t, "t_s": dev.t0_s * t,
               "es2_quadrature": float(lw["es2_q"][ti])}
        for k_ in lw["es2_mc"]:
            row[f"es2_mc_K{k_}"] = float(lw["es2_mc"][k_][ti])
            row[f"es2_mc_se_K{k_}"] = float(lw["es2_se"][k_][ti])
        for (name, trt), tgt in mix_target.items():
            row[f"mix_factor_{name}_{trt}"] = float(lw["base"][(name, trt)][ti])
            row[f"mix_target_{name}_{trt}"] = tgt
            cv = float(lw["base"][(name, trt)][ti])
            row[f"mix_at_bound_{name}_{trt}"] = int(cv >= 0.999 * e11.mix_c_hi or (ti > 0 and cv <= 1.001 * e11.mix_c_lo))
        rows_l.append(row)
    for kc in hcal:
        lo_p, hi_p = percentile_interval(q_star[kc], e9.ci_level)
        j_lo, j_hi = win[kc]
        cl, trt = kc
        cal_rows.append({"variant": vname, "read": trt, "class": cl,
                         "rules": " ".join(r[0] for r in RULES if CLASS[r[3]] == cl), "n_cal": n_cal,
                         "theta": theta[kc], "theta_ci_lo": theta[kc] * lo_p, "theta_ci_hi": theta[kc] * hi_p,
                         "factor_used_lo": used[kc][0], "factor_used_hi": used[kc][1],
                         "window_q_lo": float(edges[j_lo - 1]), "window_q_hi": float(edges[j_hi + 1])})
        tag = f"{trt}__class_{cl}"
        records[f"{tag}__hcal"] = hcal[kc]
        records[f"{tag}__q_star"] = q_star[kc]
        records[f"{tag}__q_jk"] = q_jk[kc]
        records[f"{tag}__window"] = np.array(win[kc])
    worst = {}
    for r in rows_f:
        k_ = (r["read"], r["rule"])
        worst[k_] = max(worst.get(k_, 0.0), r["fpr_hi"])
    log.info("variant %s (laws %s): n_cal %d, n_eval %d, t/t0 up to %g; largest upper bound of the false-alarm "
             "rate, read noise per time point: %s; cells exact %s, factors inside the stored cells %s; %.1f s",
             vname, lname, n_cal, n_eval, t_grid[-1],
             ", ".join(f"{k_[1]} {v_:.4f}" for k_, v_ in worst.items() if k_[0] == "per_time"), ok_exact, ok_win,
             time.perf_counter() - tc)
    return rows_f, rows_c, rows_d, rows_l, cal_rows, records, {"exact": ok_exact, "window": ok_win}


# ---------------------------------------------------------------------------
# reproduction of E9, primary claims, overhead, files
# ---------------------------------------------------------------------------

def reproduce_e9(run_dir, variants, log):
    """R0: band_direct and band_ratio on the E9 arrays equal the E9 records (counts per array, group and t,
    array alarms, theta0, rho, the ratio scale), both read treatments. Returns (comparisons, status)."""
    e9_dir = ROOT / "results" / "E9" / "20261220_0518" / "records"
    n_chk, ok, missing = 0, True, []
    for vname, dname, g_min, n_eval, branch, lname in variants:
        if branch != 41 or lname != dname:
            continue
        f9 = e9_dir / f"{vname}_m16_c1.npz"
        f11 = run_dir / "records" / f"{vname}.npz"
        if not f9.exists() or not f11.exists():
            missing.append(vname)
            continue
        d9, d11 = np.load(f9), np.load(f11)
        same_s = np.array_equal(d9["s_eval"][:n_eval, :, 0], d11["scales"][:, :, 0])
        for trt in READS:
            for rule, ro in (("band_direct", "direct"), ("band_ratio", "ratio")):
                tag = f"{trt}__{rule}"
                same = same_s and np.array_equal(d9[f"{ro}_{trt}_cnt_band"][:n_eval], d11[f"{tag}__cnt"]) and \
                    np.array_equal(d9[f"{ro}_{trt}_any_band"][:n_eval], d11[f"{tag}__any"]) and \
                    float(d9[f"{ro}_{trt}_theta0"]) == float(d11[f"{tag}__theta"]) and \
                    np.array_equal(d9[f"{ro}_{trt}_rho"], d11[f"{tag}__base_factor"])
                log.info("R0 %s %s %s: counts, alarms, theta0, rho and ratio scale equal to E9 on the first %d arrays: "
                         "%s", vname, trt, rule, n_eval, "yes" if same else "NO")
                ok &= bool(same)
                n_chk += 1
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


def budget_of(rows, e9, e11):
    """Largest upper bound over t (BCa, and the larger of BCa and percentile), smallest lower bound over t."""
    ub = max(x["fpr_hi"] for x in rows)
    ub2 = max(max(x["fpr_hi"], x["fpr_pct_hi"]) for x in rows)
    lb = min(x["fpr_lo"] for x in rows)
    return ub, ub2, lb, int(ub <= e9.fpr_budget_ucb), int(ub <= e9.fpr_budget_ucb and lb >= e11.fpr_lo)


def primary_rows(rows_c, rows_f, e9, e11):
    """The pre-specified claims: on the fresh ensemble, both read treatments, at the last time point, the
    false-alarm rate of the primary rules against band_ratio, Holm-adjusted over all of them."""
    pv = e11.primary_variant
    sel = [r for r in rows_c if r["variant"] == pv and r["base"] == "band_ratio" and r["metric"] == "fpr"
           and r["rule"] in e11.primary_rules]
    if not sel:
        return []
    t_last = max(r["t_rel"] for r in sel)
    sel = sorted([r for r in sel if r["t_rel"] == t_last],
                 key=lambda r: (READS.index(r["read"]), e11.primary_rules.index(r["rule"])))
    adj = holm(np.array([r["p_bca"] for r in sel]))
    out = []
    for r, pa in zip(sel, adj):
        fr = [x for x in rows_f if x["variant"] == pv and x["read"] == r["read"] and x["rule"] == r["rule"]]
        ub, ub2, lb, ok_u, ok_2 = budget_of(fr, e9, e11)
        out.append({"variant": pv, "read": r["read"], "rule": r["rule"], "base": "band_ratio", "t_rel": t_last,
                    "diff": r["diff"], "diff_lo": r["diff_lo"], "diff_hi": r["diff_hi"], "p_bca": r["p_bca"],
                    "p_holm": float(pa), "lower_than_base_at_5pct": int(pa < 0.05 and r["diff"] < 0),
                    "largest_upper_bound_over_t": ub, "largest_upper_bound_bca_or_percentile": ub2,
                    "smallest_lower_bound_over_t": lb, "within_budget": ok_u, "within_budget_and_not_below": ok_2})
    return out


def overhead_rows(e9, e11):
    R, C, K = e9.R, e9.C, e9.C // e11.m
    rows = []
    for name, ro, nk, kind in RULES:
        fam = STAT[kind]
        law = "rho(t)"
        if fam in ("ref", "refprobe"):
            law += "; mu_i(t), beta_i(t) per row and group"
        elif fam == "mean":
            law += "; mu_i(t) per row and group"
        elif fam == "digital":
            law += "; (c/m) sum_j h(w_ij, t) per row and group"
        if kind in MIX_CLASS:
            law = law.replace("rho(t)", "c(t) from the law of s and the t0 law of the class")
        rows.append({
            "rule": name, "readout": ro, "reference_cells_per_array": nk,
            "words_stored_at_t0": {"ref": f"{R * K} (D^ - mu(t0))", "refprobe": f"{R * K} (D^ - mu(t0))"}.get(
                fam, f"{K} (theta_g)" if kind == "group" else "0"),
            "words_per_time_point_or_weights": {"mean": f"{R * K} (mu) or the weights ({R * C})",
                                                "ref": f"{2 * R * K} (mu, beta) or the weights ({R * C})",
                                                "refprobe": f"{2 * R * K} (mu, beta) or the weights ({R * C})",
                                                "digital": f"{R * K} (sum of h) or the weights ({R * C})"}.get(fam, "0"),
            "macs_per_inference": {"mean": R * K, "ref": R * K, "refprobe": R * K + R + K, "probe": R + K,
                                   "digital": R * K}.get(fam, R if kind == "innorm" else 0),
            "t0_measurement_inferences": {"ref": R, "refprobe": R}.get(fam, e11.n_group_cal if kind == "group" else 0),
            "probe_inferences_per_time_point": 1 if fam in ("probe", "refprobe") else 0,
            "law_per_time_point": law})
    return rows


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
    ap.add_argument("--out", default="results/E11")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()

    e9 = E9Config()
    e11 = E11Config()
    variants = VARIANTS
    if args.smoke:
        e9 = dataclasses.replace(e9, n_mvm=300, n_boot=200, law_rows=20_000)
        e11 = dataclasses.replace(e11, n_cal=20, n_ref_mc=20_000, n_group_cal=300, law_rows=20_000)
        variants = tuple(v[:3] + (30 if v[0].startswith("hermes1") and "data" not in v[0] else 20,) + v[4:]
                         for v in VARIANTS)
    inputs = [ROOT / "experiments" / n for n in (
        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E11/E11_protocol.md", "E11/independent/e11_check.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py", "E10/E10_detection_bound.py", "E10/E10_config.py",
        "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py", "E3/E3_config.py", "E3/E3_validity_domain_scan.py",
        "E1/E1_config.py")] + sorted((ROOT / "src" / "pcm_drift").glob("*.py"))
    h0 = file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E11: input files missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = {"e9": json.loads(json.dumps(dataclasses.asdict(e9))), "e11": json.loads(json.dumps(dataclasses.asdict(e11))),
            "variants": json.loads(json.dumps(variants)), "rules": json.loads(json.dumps(RULES)),
            "reads": list(READS), "smoke": args.smoke}

    prev = None
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        root = run_dir.parent.parent.parent if run_dir.parent.parent.name.lower() == "results" \
            else run_dir.parent.parent
        log = io_utils.get_logger("E11", root / "logs" / "E11" / f"E11_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            diff = [k_ for k_ in h0 if prev["input_sha256"].get(k_) != h0[k_]]
            log.info("E11 run %s: resume refused; differs from config.json: %s", runstamp,
                     ", ".join((["plan"] if prev["plan"] != plan else []) + diff))
            return 1
        log.info("E11 run %s resumed", runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp="E11", suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger("E11", paths.logs / f"E11_{runstamp}.log")
        log.info("E11 run %s starting (smoke=%s, %d variants, %d rules, read noise %s)", runstamp, args.smoke,
                 len(variants), len(RULES), " and ".join(READS))
        snap = io_utils.config_snapshot(e11, vars(args), {"runstamp": runstamp, "plan": plan,
                                                          "pcm_drift_version": pcm_drift.__version__,
                                                          "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t_start = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "records").mkdir(exist_ok=True)

    for vi, variant in enumerate(variants):
        part = run_dir / "partial" / f"{variant[0]}.json"
        if part.exists():
            log.info("variant %s: kept from an earlier segment", variant[0])
            continue
        rows_f, rows_c, rows_d, rows_l, cal_rows, records, ok = run_variant(vi, variant, e9, e11, log)
        tmp_npz = run_dir / "records" / f"{variant[0]}.tmp.npz"
        np.savez_compressed(tmp_npz, **records)
        tmp_npz.replace(run_dir / "records" / f"{variant[0]}.npz")
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fpr": rows_f, "contrasts": rows_c, "detection": rows_d, "laws": rows_l,
                                   "cal": cal_rows, "ok": ok}), encoding="utf-8")
        tmp.replace(part)

    agg = {k_: [] for k_ in ("fpr", "contrasts", "detection", "laws", "cal")}
    oks = []
    for variant in variants:
        d = json.loads((run_dir / "partial" / f"{variant[0]}.json").read_text(encoding="utf-8"))
        for k_ in agg:
            agg[k_] += d[k_]
        oks.append(d["ok"])
    prim = primary_rows(agg["contrasts"], agg["fpr"], e9, e11)
    for name in ("fpr", "contrasts", "detection", "laws"):
        write_csv(run_dir / f"{name}.csv", agg[name])
    write_csv(run_dir / "calibration.csv", agg["cal"])
    write_csv(run_dir / "primary.csv", prim)
    write_csv(run_dir / "overhead.csv", overhead_rows(e9, e11))
    log.info("written: fpr.csv (%d rows), contrasts.csv (%d), detection.csv (%d), laws.csv (%d), calibration.csv (%d), "
             "primary.csv (%d), overhead.csv (%d)", len(agg["fpr"]), len(agg["contrasts"]), len(agg["detection"]),
             len(agg["laws"]), len(agg["cal"]), len(prim), len(RULES))

    for variant in variants:
        for trt in READS:
            by = {}
            for r in agg["fpr"]:
                if r["variant"] == variant[0] and r["read"] == trt:
                    by.setdefault(r["rule"], []).append(r)
            bud = {k_: budget_of(rs, e9, e11) for k_, rs in by.items()}
            ok_b = [k_ for k_, b_ in bud.items() if b_[3]]
            ok_2 = [k_ for k_, b_ in bud.items() if b_[1] <= e9.fpr_budget_ucb]
            low = [k_ for k_, b_ in bud.items() if b_[3] and not b_[4]]
            log.info("budget criterion, %s, read noise %s (largest two-stage upper bound over t <= %.3f): %d of %d "
                     "rules: %s; %d with the larger of the BCa and percentile bounds; within budget but with a lower "
                     "bound below %.3f: %s", variant[0], trt, e9.fpr_budget_ucb, len(ok_b), len(by), ", ".join(ok_b),
                     len(ok_2), e11.fpr_lo, ", ".join(low) if low else "none")
    for r in prim:
        log.info("primary claim, %s, read noise %s, t/t0 %g: %s - band_ratio %+.5f [%+.5f, %+.5f], p %.4f, Holm %.4f; "
                 "bounds over t [%.4f, %.4f], within budget %s, and not below %.3f %s", r["variant"], r["read"],
                 r["t_rel"], r["rule"], r["diff"], r["diff_lo"], r["diff_hi"], r["p_bca"], r["p_holm"],
                 r["smallest_lower_bound_over_t"], r["largest_upper_bound_over_t"],
                 "yes" if r["within_budget"] else "no", e11.fpr_lo, "yes" if r["within_budget_and_not_below"] else "no")
    same_law = {v[0] for v in variants if v[1] == v[5]}
    for label, keep in (("laws of the data model", True), ("laws of another model", False)):
        lrows = [r for r in agg["laws"] if "rel_err" in r and (r["variant"] in same_law) == keep]
        if lrows:
            errs = [abs(r["rel_err"]) for r in lrows]
            shp = [abs(r["shape_err"]) for r in lrows]
            log.info("law check, %s: |sigma_law / sigma_sim - 1| median %.4f, max %.4f, %d of %d rows above their "
                     "tolerance; shape |rho_law / rho_sim - 1| median %.4f, max %.4f, %d rows above", label,
                     float(np.median(errs)), float(np.max(errs)), sum(1 for r in lrows if r["flag"]), len(lrows),
                     float(np.median(shp)), float(np.max(shp)), sum(1 for r in lrows if r["flag_shape"]))
    zs = [abs(r["es2_mc_K1"] - r["es2_quadrature"]) / r["es2_mc_se_K1"] for r in agg["laws"]
          if r.get("rule") == "reference_cells" and r["es2_mc_se_K1"] > 0]
    log.info("reference-cell law: |E[s^2] Monte Carlo - quadrature| / standard error, K = 1: max %.2f",
             max(zs) if zs else 0.0)
    a_ = (1 - e9.ci_level) / 2
    for variant in variants:
        t0 = [r for r in agg["fpr"] if r["variant"] == variant[0] and r["t_rel"] == 1.0 and r["rule"] in CLASS_RULE.values()]
        n_ab = sum(1 for r in t0 if r["fpr_lo"] > e11.fpr0)
        n_be = sum(1 for r in t0 if r["fpr_hi"] < e11.fpr0)
        log.info("coverage at t0, %s (every class and read treatment; target exactly %.3f; the intervals share arrays): "
                 "%d of %d above it (P(X >= %d) = %.3f if independent), %d below it (P = %.3f)", variant[0], e11.fpr0,
                 n_ab, len(t0), n_ab, binom_tail(n_ab, len(t0), a_), n_be, binom_tail(n_be, len(t0), a_))
    ok_exact = all(o["exact"] for o in oks)
    ok_win = all(o["window"] for o in oks)
    log.info("R2 stored cells exact at every rule's threshold, every threshold factor inside the stored cells: %s",
             "PASS" if (ok_exact and ok_win) else "FAIL")
    ok_r0 = True
    if args.smoke:
        log.info("R0 reproduction of E9: not applicable to a smoke run")
    else:
        n_r0, ok_r0, miss = reproduce_e9(run_dir, variants, log)
        if miss:
            log.info("R0 reproduction of E9: NOT RUN for %s (E9 records not found)", ", ".join(miss))
        log.info("R0 reproduction of E9 (%d comparisons): %s", n_r0,
                 ("PASS" if ok_r0 else "FAIL") if n_r0 else "NOT RUN")
    h1 = file_hashes(inputs)
    ok_in = h1 == (h0 if prev is None else prev["input_sha256"])
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E11 run %s complete in %.1f s; every number above traces to %s", runstamp,
             time.perf_counter() - t_start, run_dir)
    return 0 if (ok_exact and ok_win and ok_in and ok_r0) else 1


if __name__ == "__main__":
    sys.exit(main())
