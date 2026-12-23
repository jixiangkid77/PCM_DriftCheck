#!/usr/bin/env python3
"""E9: the band under measurement-fitted PCM statistics.

E1 to E8 use provisional device parameters without read noise. Here every
cell of the differential encoding is a device of a published, measurement-
fitted model (HERMES single device as the main model; HERMES two devices, the
earlier IBM model and a RESET device at 0 as sensitivities): programming noise
that depends on the target, drift exponents with target-dependent mean and
spread, and accumulated read noise; the ratio reference cell is such a device
too. For each configuration I calibrate theta0 on an independent ensemble,
apply the band theta0 rho(t) with rho from the extended variance law
(`pcm_drift.measured_model`), and report on the evaluation ensemble the
residual spread against the law, the false-alarm rate and the array alarm
rate of the band, of the constant tolerance and of the band whose law leaves
out read noise, with two-stage BCa intervals, the spread over groups and
arrays and the frozen share; with the direct readout (check before the ratio
scaling) and the ratio readout; with read noise drawn once per time point (the
convention of the fitted models), drawn anew for every inference, and switched
off. The read-noise treatments and the readouts use the same arrays, and the
variants at the same (m, c) use the same draws, so their differences get
paired intervals.

Run from the project root:

    python experiments/E9/E9_measured_statistics.py              (full run)
    python experiments/E9/E9_measured_statistics.py --smoke      (pipeline check)
    python experiments/E9/E9_measured_statistics.py --resume results/E9/<runstamp>

Outputs per run: results/E9/<runstamp>/{config.json, fpr.csv, contrasts.csv,
main_first_arrays.csv, variant_contrasts.csv, sigma.csv, calibration.csv,
composition.csv, device_table.csv, device_drift.csv, records/<cell>.npz,
partial/<cell>.json}, logs/E9/E9_<runstamp>.log.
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

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import drift_model, io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.measured_model import MeasuredLaw  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E9_config import E9Config, VARIANTS  # noqa: E402
from E3_1_backtest_scale import (bca_interval, edges_of, percentile_interval,  # noqa: E402
                                 quantile_from_hist, spreads, t0_coverage)

COMBOS = [(ro, md) for md in ("per_time", "per_inference", "off") for ro in ("direct", "ratio")]
METRICS = ("fpr", "alarm")
MAIN_PAIR = (16, 1)


def rules_of(md):
    """Decision rules evaluated for a read treatment (band_off differs from band only with read noise)."""
    return ("band", "const", "band_off") if md != "off" else ("band", "const")


def t_grid_of(dev, e9):
    k = int(math.ceil(math.log10(e9.horizon_s / dev.t0_s) - 1e-12))
    return [10.0 ** i for i in range(k + 1)]


def streams(e9, branch, m, c, a):
    # the variant is not part of the seed: at the same (m, c) all variants use the same
    # draws (paired), and the sensitivity cells share their arrays with the first ones of
    # the main cell
    ss = np.random.SeedSequence([e9.seed_base, branch, m, c, a])
    return [np.random.default_rng(s) for s in ss.spawn(4)]  # device, read, inference, inputs


def build(e9, dev, g_min, m, c, rng_dev, rng_in, n_mvm):
    """One array: weights, checksum values, programmed devices, drift exponents, inputs."""
    R, C, K = e9.R, e9.C, e9.C // m
    W = np.clip(rng_dev.normal(0.0, e9.w_sigma, (R, C)), -1.0, 1.0)
    U = np.clip((c / m) * W.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
    V = np.concatenate([W, U], axis=1)
    gt_p = g_min + (1.0 - g_min) * np.maximum(V, 0.0)
    gt_n = g_min + (1.0 - g_min) * np.maximum(-V, 0.0)
    xi_p, xi_n, ze_p, ze_n = rng_dev.standard_normal((4, R, C + K))
    x_ref, z_ref = rng_dev.standard_normal(2)
    return {
        "gp": dev.program(gt_p, xi_p), "gn": dev.program(gt_n, xi_n),
        "nup": dev.drift_nu(gt_p, ze_p), "nun": dev.drift_nu(gt_n, ze_n),
        "gr": float(dev.program(np.array(e9.g_ref), x_ref)),
        "nur": float(dev.drift_nu(np.array(e9.g_ref), z_ref)),
        "X": rng_in.random((n_mvm, R)),
    }


def group_defect(L, m, c, C):
    R = L.shape[0]
    K = C // m
    return L[:, C:] - (c / m) * L[:, :C].reshape(R, K, m).sum(axis=2)


def residuals_at(arr, dev, t, m, c, e9, rng_read, rng_inf):
    """Residuals (N x K) of the three read treatments and the two reference readings at t."""
    C = e9.C
    Gp = dev.drifted(arr["gp"], arr["nup"], t)
    Gn = dev.drifted(arr["gn"], arr["nun"], t)
    X = arr["X"]
    r_off = X @ group_defect(Gp - Gn, m, c, C)
    ep, en = rng_read.standard_normal((2,) + Gp.shape)
    Lr = dev.read(arr["gp"], Gp, t, ep) - dev.read(arr["gn"], Gn, t, en)
    r_pt = X @ group_defect(Lr, m, c, C)
    F = float(dev.read_factor(t))
    vp = (np.abs(Gp) * dev.q_read(arr["gp"]) * F) ** 2
    vn = (np.abs(Gn) * dev.q_read(arr["gn"]) * F) ** 2
    vc = vp + vn
    K = C // m
    Vn = vc[:, C:] + (c / m) ** 2 * vc[:, :C].reshape(-1, K, m).sum(axis=2)
    z = rng_inf.standard_normal(r_off.shape)
    r_pi = r_off + np.sqrt((X * X) @ Vn) * z
    Gr_drift = dev.drifted(np.array(arr["gr"]), np.array(arr["nur"]), t)
    er = rng_read.standard_normal()
    Gr_read = float(dev.read(np.array(arr["gr"]), Gr_drift, t, er))
    return {"per_time": r_pt, "per_inference": r_pi, "off": r_off}, Gr_read, float(Gr_drift)


def win_counts(stat, thr, j_lo, j_hi):
    """Counts of the cells j_lo ... j_hi+1 (cell i: i thresholds strictly below) and above them."""
    idx = np.searchsorted(thr, stat.ravel(), side="left")
    full = np.bincount(np.clip(idx, j_lo - 1, j_hi + 2) - (j_lo - 1), minlength=j_hi - j_lo + 4)
    return full[1:-1].astype(np.int32), np.int32(full[-1])


def window_top(cells, above):
    """ctw[..., i] = count of the window cells at positions >= i plus the count above."""
    return np.concatenate([np.cumsum(cells[..., ::-1], axis=-1)[..., ::-1],
                           np.zeros(cells.shape[:-1] + (1,), cells.dtype)], axis=-1) + above[..., None]


def above_window(ctw, cells, log_e, j_lo, q):
    """Exceedances of q times the threshold from the stored cells (log-linear split)."""
    lq = np.log(q)
    j = int(np.searchsorted(log_e, lq, side="left")) - 1   # e[j] < q <= e[j+1]
    k = j + 1 - j_lo                                      # position of cell j+1 in the window
    if k < 0 or k > cells.shape[-1] - 1:
        raise ValueError(f"threshold factor {q} outside the stored cells")
    part = (log_e[j + 1] - lq) / (log_e[j + 1] - log_e[j])
    return ctw[..., k + 1] + part * cells[..., k]


def counts_at(ctw, cells, log_e, j_lo, qs, mult):
    """Per-array exceedances at factor qs[b] * mult[t] for every b and t: (B, n, T)."""
    B, T = len(qs), cells.shape[1]
    out = np.empty((B, cells.shape[0], T))
    for ti in range(T):
        for b in range(B):
            out[b, :, ti] = above_window(ctw[:, ti], cells[:, ti], log_e, j_lo, qs[b] * mult[ti])
    return out


def rule_inputs(rule, mult_off):
    """Per metric: (stored cells key, threshold factor per t relative to them, exact-count key)."""
    out = {}
    for met in METRICS:
        h = {"fpr": "hb", "alarm": "mb"}[met] if rule != "const" else {"fpr": "hc", "alarm": "mc"}[met]
        exact = {"fpr": "cnt", "alarm": "any"}[met] + "_" + rule
        mult = mult_off if rule == "band_off" else np.ones_like(mult_off)
        out[met] = (h, mult, exact)
    return out


def file_hashes(paths):
    return {Path(p).relative_to(ROOT).as_posix():
            hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None
            for p in paths}


def run_cell(vi, vname, dname, g_min, m, c, e9, log):
    """One (variant, m, c): calibration, evaluation, law, rates, intervals and in-cell contrasts."""
    tc = time.perf_counter()
    dev = MODELS[dname]
    t_grid = t_grid_of(dev, e9)
    T, K, N = len(t_grid), e9.C // m, e9.n_mvm
    is_main = (vname, m, c) == tuple(e9.main)
    n_cal = e9.n_cal
    n_eval = e9.n_eval_main if is_main else e9.n_eval
    edges = edges_of(e9)
    log_e = np.log(edges)

    # law: rho per combo (with and without read noise), sigma per combo and t
    law_rd = MeasuredLaw(dev, g_min, e9.w_sigma, e9.R, e9.g_ref, e9.law_rows, e9.law_seed, read_noise=True)
    law_off = MeasuredLaw(dev, g_min, e9.w_sigma, e9.R, e9.g_ref, e9.law_rows, e9.law_seed, read_noise=False)
    sig_law, sig_off = {}, {}
    for ro in ("direct", "ratio"):
        s_rd = law_rd.sigma_r(m, c, t_grid, ro == "ratio")
        s_of = law_off.sigma_r(m, c, t_grid, ro == "ratio")
        sig_law[(ro, "per_time")] = sig_law[(ro, "per_inference")] = s_rd
        sig_law[(ro, "off")] = s_of
        for md in ("per_time", "per_inference", "off"):
            sig_off[(ro, md)] = s_of
    rho = {k: v / v[0] for k, v in sig_law.items()}
    rho_off = {k: v / v[0] for k, v in sig_off.items()}
    mult_off = {k: rho_off[k] / rho[k] for k in COMBOS}   # band_off = band * mult_off(t)

    # calibration ensemble: t0 statistics per read treatment (s = 1 at t0)
    cal0 = {md: [] for md in e9.read_modes}
    for a in range(n_cal):
        rd, rr, ri, rin = streams(e9, e9.branch_cal, m, c, a)
        arr = build(e9, dev, g_min, m, c, rd, rin, N)
        res, _, _ = residuals_at(arr, dev, t_grid[0], m, c, e9, rr, ri)
        for md in e9.read_modes:
            cal0[md].append(np.abs(res[md]))
    theta0, hcal = {}, {}
    for ro, md in COMBOS:
        theta0[(ro, md)] = float(np.quantile(np.concatenate([x.ravel() for x in cal0[md]]), 1.0 - e9.fpr0))
        th = theta0[(ro, md)]
        hcal[(ro, md)] = np.stack([np.bincount(np.searchsorted(th * edges, x.ravel(), side="left"),
                                               minlength=len(edges) + 1) for x in cal0[md]]).astype(np.int32)
    del cal0

    # stage 1 of the bootstrap and the calibration jackknife, before evaluation, so the
    # stored cells cover every threshold factor that will be used
    brng = np.random.default_rng(np.random.SeedSequence([e9.seed_base, e9.branch_bootstrap, m, c]))
    wc_all = np.stack([np.bincount(brng.integers(0, n_cal, n_cal), minlength=n_cal)
                       for _ in range(e9.n_boot)])
    we_all = np.stack([np.bincount(brng.integers(0, n_eval, n_eval), minlength=n_eval)
                       for _ in range(e9.n_boot)]).astype(np.float64)
    q_star, q_jk, win, used = {}, {}, {}, {}
    for key in COMBOS:
        h = hcal[key]
        q_star[key] = np.array([quantile_from_hist(w @ h, log_e, 1.0 - e9.fpr0) for w in wc_all])
        tot = h.sum(axis=0)
        q_jk[key] = np.array([quantile_from_hist(tot - h[j], log_e, 1.0 - e9.fpr0) for j in range(n_cal)])
        qa = np.concatenate([q_star[key], q_jk[key]])
        mults = np.concatenate([[1.0], mult_off[key]]) if key[1] != "off" else np.array([1.0])
        u = np.outer(qa, mults).ravel()
        used[key] = (float(u.min()), float(u.max()))
        lo = min(e9.window_lo, used[key][0])
        hi = max(e9.window_hi, used[key][1])
        j_lo = max(int(np.searchsorted(log_e, np.log(lo), side="left")) - 1, 1)
        j_hi = min(int(np.searchsorted(log_e, np.log(hi), side="left")), len(log_e) - 2)
        win[key] = (j_lo, j_hi)

    # evaluation ensemble
    rec = {}
    for key in COMBOS:
        j_lo, j_hi = win[key]
        nw = j_hi - j_lo + 2
        R_ = {"s1": np.zeros((n_eval, T, K)), "s2": np.zeros((n_eval, T, K))}
        for rule in rules_of(key[1]):
            R_["cnt_" + rule] = np.zeros((n_eval, T, K), np.int32)
            R_["any_" + rule] = np.zeros((n_eval, T), np.int32)
        for h in ("hb", "mb", "hc", "mc"):
            R_[h] = np.zeros((n_eval, T, nw), np.int32)
            R_[h + "_above"] = np.zeros((n_eval, T), np.int32)
        rec[key] = R_
    s_eval = np.zeros((n_eval, T, 2))   # ratio scale with and without read noise
    for a in range(n_eval):
        rd, rr, ri, rin = streams(e9, e9.branch_eval, m, c, a)
        arr = build(e9, dev, g_min, m, c, rd, rin, N)
        g0_read = g0_drift = None
        for ti, t in enumerate(t_grid):
            res, gr_read, gr_drift = residuals_at(arr, dev, t, m, c, e9, rr, ri)
            if ti == 0:
                g0_read, g0_drift = gr_read, gr_drift
            s_read, s_off = g0_read / gr_read, g0_drift / gr_drift
            s_eval[a, ti] = (s_read, s_off)
            for ro, md in COMBOS:
                key = (ro, md)
                s = 1.0 if ro == "direct" else (s_off if md == "off" else s_read)
                u = s * res[md]
                st = np.abs(u)
                smax = st.max(axis=1)
                R_ = rec[key]
                th = theta0[key]
                fb = th * rho[key][ti]
                thr = {"band": fb, "const": th, "band_off": fb * mult_off[key][ti]}
                for rule in rules_of(md):
                    ex = st > thr[rule]
                    R_["cnt_" + rule][a, ti] = ex.sum(axis=0)
                    R_["any_" + rule][a, ti] = ex.any(axis=1).sum()
                R_["s1"][a, ti] = u.sum(axis=0)
                R_["s2"][a, ti] = (u * u).sum(axis=0)
                j_lo, j_hi = win[key]
                R_["hb"][a, ti], R_["hb_above"][a, ti] = win_counts(st, fb * edges, j_lo, j_hi)
                R_["mb"][a, ti], R_["mb_above"][a, ti] = win_counts(smax, fb * edges, j_lo, j_hi)
                R_["hc"][a, ti], R_["hc_above"][a, ti] = win_counts(st, th * edges, j_lo, j_hi)
                R_["mc"][a, ti], R_["mc_above"][a, ti] = win_counts(smax, th * edges, j_lo, j_hi)

    # rates and intervals
    rows_f, rows_s, cal_rows, rows_c = [], [], [], []
    ok_exact, ok_win = True, True
    ok_finite = bool(np.all(np.isfinite(s_eval)))
    records = {"t_rel": np.asarray(t_grid), "s_eval": s_eval, "w_cal": wc_all.astype(np.int16),
               "w_eval": we_all.astype(np.int16), "log_edges": log_e}
    mid = e9.hist_bins // 2
    den = {"fpr": float(N * K), "alarm": float(N)}
    est, boot, jkc, jke = {}, {}, {}, {}
    for key in COMBOS:
        ro, md = key
        R_ = rec[key]
        j_lo, j_hi = win[key]
        tag = f"{ro}_{md}"
        k1 = mid + 1 - j_lo   # cells at positions >= k1 lie above the threshold itself
        for rule in ("band", "const"):
            for met, (h, _, ex) in rule_inputs(rule, mult_off[key]).items():
                exact = R_[ex] if met == "alarm" else R_[ex].sum(axis=-1)
                ok_exact &= bool(np.array_equal(R_[h + "_above"] + R_[h][..., k1:].sum(axis=-1), exact))
        ok_win &= bool(edges[j_lo - 1] < used[key][0] and used[key][1] <= edges[j_hi + 1])
        ctw = {h: window_top(R_[h].astype(np.int64), R_[h + "_above"].astype(np.int64))
               for h in ("hb", "mb", "hc", "mc")}
        for rule in rules_of(md):
            for met, (h, mult, ex) in rule_inputs(rule, mult_off[key]).items():
                fixed = (R_[ex] if met == "alarm" else R_[ex].sum(axis=-1)).astype(np.float64)
                k = (key, rule, met)
                est[k] = fixed.sum(0) / (n_eval * den[met])
                cb = counts_at(ctw[h], R_[h], log_e, j_lo, q_star[key], mult)          # (B, n, T)
                boot[k] = np.einsum("bn,bnt->bt", we_all, cb) / (we_all.sum(1)[:, None] * den[met])
                cj = counts_at(ctw[h], R_[h], log_e, j_lo, q_jk[key], mult)            # (n_cal, n, T)
                jkc[k] = cj.sum(axis=1) / (n_eval * den[met])
                jke[k] = (fixed.sum(0) - fixed) / ((n_eval - 1) * den[met])
                records[f"{tag}_{rule}_{met}_boot"] = boot[k]
                records[f"{tag}_{rule}_{met}_jk_cal"] = jkc[k]
                records[f"{tag}_{rule}_{met}_jk_eval"] = jke[k]
        # law check with the array jackknife of sigma_sim
        A1 = R_["s1"].sum(axis=2)
        A2 = R_["s2"].sum(axis=2)
        n_all = n_eval * N * K
        mu_sim = A1.sum(0) / n_all
        sd_sim = np.sqrt(np.maximum(A2.sum(0) / n_all - mu_sim ** 2, 0.0))
        mu_j = (A1.sum(0) - A1) / (n_all - N * K)
        sd_j = np.sqrt(np.maximum((A2.sum(0) - A2) / (n_all - N * K) - mu_j ** 2, 0.0))
        se_sd = np.sqrt((n_eval - 1) / n_eval * ((sd_j - sd_j.mean(0)) ** 2).sum(0))
        for ti, t in enumerate(t_grid):
            row = {"variant": vname, "model": dname, "g_min": g_min, "m": m, "c": c, "readout": ro,
                   "read_noise": md, "t_rel": t, "t_s": dev.t0_s * t, "n_cal": n_cal, "n_eval": n_eval,
                   "theta0": theta0[key], "rho": float(rho[key][ti]),
                   "f_band": float(theta0[key] * rho[key][ti]),
                   "rho_off_law": float(rho_off[key][ti]) if md != "off" else ""}
            for rule in ("band", "const", "band_off"):
                for met in METRICS:
                    col = f"{met}_{rule}"
                    if rule not in rules_of(md):
                        row[col] = row[col + "_lo"] = row[col + "_hi"] = ""
                        continue
                    k = (key, rule, met)
                    b = bca_interval(boot[k][:, ti], est[k][ti], [jkc[k][:, ti], jke[k][:, ti]], e9.ci_level)
                    row[col] = float(est[k][ti])
                    row[col + "_lo"], row[col + "_hi"] = b
            pb = percentile_interval(boot[(key, "band", "fpr")][:, ti], e9.ci_level)
            row["fpr_band_pct_lo"], row["fpr_band_pct_hi"] = pb
            row.update(spreads(R_["cnt_band"][:, ti, :], R_["s1"][:, ti, :], R_["s2"][:, ti, :],
                               R_["any_band"][:, ti], N))
            rows_f.append(row)
            rel = sig_law[key][ti] / sd_sim[ti] - 1.0
            rows_s.append({"variant": vname, "model": dname, "g_min": g_min, "m": m, "c": c,
                           "readout": ro, "read_noise": md, "t_rel": t, "t_s": dev.t0_s * t,
                           "sigma_sim": float(sd_sim[ti]), "sigma_sim_se": float(se_sd[ti]),
                           "mean_sim": float(mu_sim[ti]), "sigma_model": float(sig_law[key][ti]),
                           "rel_err": float(rel), "flag": "LAW" if abs(rel) > e9.law_tol_rel else ""})
        lo_p, hi_p = percentile_interval(q_star[key], e9.ci_level)
        cal_rows.append({"variant": vname, "model": dname, "g_min": g_min, "m": m, "c": c,
                         "readout": ro, "read_noise": md, "n_cal": n_cal, "n_eval": n_eval,
                         "theta0": theta0[key], "theta0_ci_lo": theta0[key] * lo_p,
                         "theta0_ci_hi": theta0[key] * hi_p,
                         "factor_used_lo": used[key][0], "factor_used_hi": used[key][1],
                         "window_q_lo": float(edges[j_lo - 1]), "window_q_hi": float(edges[j_hi + 1])})
        for k_, v_ in R_.items():
            records[f"{tag}_{k_}"] = v_
        records[f"{tag}_hcal"] = hcal[key]
        records[f"{tag}_q_star"] = q_star[key]
        records[f"{tag}_q_jk"] = q_jk[key]
        records[f"{tag}_window"] = np.array([j_lo, j_hi])
        records[f"{tag}_theta0"] = np.float64(theta0[key])
        records[f"{tag}_rho"] = rho[key]
        records[f"{tag}_rho_off_law"] = rho_off[key]
        records[f"{tag}_sigma_model"] = sig_law[key]

    # contrasts inside the cell: the combinations share the bootstrap weights and the jackknife
    contrasts = []
    for md in e9.read_modes:
        contrasts.append((f"ratio-direct|{md}", ("ratio", md), "band", ("direct", md), "band"))
    for ro in e9.readouts:
        for md in ("per_inference", "off"):
            contrasts.append((f"{md}-per_time|{ro}", (ro, md), "band", (ro, "per_time"), "band"))
        for md in ("per_time", "per_inference"):
            contrasts.append((f"band_off-band|{ro}|{md}", (ro, md), "band_off", (ro, md), "band"))
        contrasts.append((f"const-band|{ro}|per_time", (ro, "per_time"), "const", (ro, "per_time"), "band"))
    for name, ka, ra, kb, rb in contrasts:
        for met in METRICS:
            A, B = (ka, ra, met), (kb, rb, met)
            for ti, t in enumerate(t_grid):
                d = float(est[A][ti] - est[B][ti])
                lo, hi = bca_interval(boot[A][:, ti] - boot[B][:, ti], d,
                                      [jkc[A][:, ti] - jkc[B][:, ti], jke[A][:, ti] - jke[B][:, ti]],
                                      e9.ci_level)
                rows_c.append({"variant": vname, "model": dname, "g_min": g_min, "m": m, "c": c,
                               "contrast": name, "metric": met, "t_rel": t, "t_s": dev.t0_s * t,
                               "a": float(est[A][ti]), "b": float(est[B][ti]), "diff": d,
                               "diff_lo": lo, "diff_hi": hi})

    worst = max(abs(r["rel_err"]) for r in rows_s)
    pt = [r for r in rows_f if r["readout"] == "ratio" and r["read_noise"] == "per_time"]
    log.info("cell %s m=%d c=%d: n_cal %d, n_eval %d, t/t0 up to %g; largest |law error| %.3f; "
             "ratio/per-time band FPR %.4f..%.4f (largest upper bound %.4f); cells exact %s, "
             "factors inside the stored cells %s, ratio scale finite %s; %.1f s",
             vname, m, c, n_cal, n_eval, t_grid[-1], worst, min(r["fpr_band"] for r in pt),
             max(r["fpr_band"] for r in pt), max(r["fpr_band_hi"] for r in pt), ok_exact, ok_win,
             ok_finite, time.perf_counter() - tc)
    return rows_f, rows_s, cal_rows, rows_c, records, {"exact": ok_exact, "window": ok_win,
                                                       "finite": ok_finite}


def first_and_variant_rows(run_dir, cells, e9):
    """Main cell on its first n_eval arrays, and the paired differences of the variants at (16, 1).

    All cells at (16, 1) use the same calibration bootstrap weights (same seed, same n_cal);
    the evaluation weights of these rows come from their own stream (branch_contrast) over
    the first n_eval arrays, the arrays the sensitivity cells share with the main cell.
    """
    m, c = MAIN_PAIR
    pc = [x for x in cells if (x[4], x[5]) == MAIN_PAIR]
    main = [x for x in pc if (x[1], x[4], x[5]) == tuple(e9.main)]
    if not main:
        return [], []
    n1 = e9.n_eval
    N, K = e9.n_mvm, e9.C // m
    den = {"fpr": float(N * K), "alarm": float(N)}
    crng = np.random.default_rng(np.random.SeedSequence([e9.seed_base, e9.branch_contrast, m, c]))
    W = np.stack([np.bincount(crng.integers(0, n1, n1), minlength=n1)
                  for _ in range(e9.n_boot)]).astype(np.float64)
    load = {x[1]: np.load(run_dir / "records" / f"{x[1]}_m{x[4]}_c{x[5]}.npz") for x in pc}
    mname = main[0][1]
    log_e = load[mname]["log_edges"]

    def parts(vname, key, rule, met):
        """Estimate, replicates and jackknives on the first n1 arrays of a cell."""
        Z = load[vname]
        tag = f"{key[0]}_{key[1]}"
        h = {"fpr": "hb", "alarm": "mb"}[met] if rule == "band" else {"fpr": "hc", "alarm": "mc"}[met]
        cells_ = Z[f"{tag}_{h}"][:n1]
        above = Z[f"{tag}_{h}_above"][:n1]
        j_lo = int(Z[f"{tag}_window"][0])
        ex = Z[f"{tag}_{'cnt' if met == 'fpr' else 'any'}_{rule}"][:n1]
        fixed = (ex.sum(axis=-1) if met == "fpr" else ex).astype(np.float64)
        ones = np.ones(fixed.shape[1])
        ctw = window_top(cells_.astype(np.int64), above.astype(np.int64))
        cb = counts_at(ctw, cells_, log_e, j_lo, Z[f"{tag}_q_star"], ones)
        bt = np.einsum("bn,bnt->bt", W, cb) / (W.sum(1)[:, None] * den[met])
        cj = counts_at(ctw, cells_, log_e, j_lo, Z[f"{tag}_q_jk"], ones)
        jc = cj.sum(axis=1) / (n1 * den[met])
        je = (fixed.sum(0) - fixed) / ((n1 - 1) * den[met])
        return fixed.sum(0) / (n1 * den[met]), bt, jc, je

    Zm = load[mname]
    t_main = Zm["t_rel"]
    rows_first, rows_var = [], []
    for key in COMBOS:
        tag = f"{key[0]}_{key[1]}"
        res = {(r, met): parts(mname, key, r, met) for r in ("band", "const") for met in METRICS}
        for ti, t in enumerate(t_main):
            row = {"variant": mname, "m": m, "c": c, "readout": key[0], "read_noise": key[1],
                   "t_rel": float(t), "n_eval": n1}
            for (r, met), (e, bt, jc, je) in res.items():
                col = f"{met}_{r}"
                row[col] = float(e[ti])
                row[col + "_lo"], row[col + "_hi"] = bca_interval(bt[:, ti], e[ti], [jc[:, ti], je[:, ti]],
                                                                  e9.ci_level)
            row.update(spreads(Zm[f"{tag}_cnt_band"][:n1, ti, :], Zm[f"{tag}_s1"][:n1, ti, :],
                               Zm[f"{tag}_s2"][:n1, ti, :], Zm[f"{tag}_any_band"][:n1, ti], N))
            rows_first.append(row)
        for vi, vname, dname, g_min, mm, cc in pc:
            if vname == mname:
                continue
            T = min(len(t_main), len(load[vname]["t_rel"]))
            for r in ("band", "const"):
                for met in METRICS:
                    ev, bv, jcv, jev = parts(vname, key, r, met)
                    em, bm, jcm, jem = res[(r, met)]
                    for ti in range(T):
                        d = float(ev[ti] - em[ti])
                        lo, hi = bca_interval(bv[:, ti] - bm[:, ti], d,
                                              [jcv[:, ti] - jcm[:, ti], jev[:, ti] - jem[:, ti]], e9.ci_level)
                        rows_var.append({"variant": vname, "reference": mname, "m": m, "c": c,
                                         "readout": key[0], "read_noise": key[1], "rule": r, "metric": met,
                                         "t_rel": float(t_main[ti]), "n_eval": n1, "a": float(ev[ti]),
                                         "b": float(em[ti]), "diff": d, "diff_lo": lo, "diff_hi": hi})
    return rows_first, rows_var


def composition(vname, dname, g_min, m, c, e9):
    """E[Delta^2] with programming noise only, with drift added and with read noise added; the
    shares of the full E[Delta^2] carried by the value part, the checksum cell and the data cells."""
    dev = MODELS[dname]
    t_grid = t_grid_of(dev, e9)
    kw = dict(w_sigma=e9.w_sigma, R=e9.R, g_ref=e9.g_ref, n_rows=e9.law_rows, seed=e9.law_seed)
    full = MeasuredLaw(dev, g_min, **kw).defect_moments(m, c, t_grid)
    prog = MeasuredLaw(dev, g_min, read_noise=False, drift=False, **kw).defect_moments(m, c, t_grid)
    prog_drift = MeasuredLaw(dev, g_min, read_noise=False, **kw).defect_moments(m, c, t_grid)
    law = MeasuredLaw(dev, g_min, **kw)
    w, u = law._rows(m, c)
    rows = []
    for ti, t in enumerate(t_grid):
        e2, dev_part, val_part = full[ti]
        h, ve = law.logical(t)
        ck = float(np.interp(u, law._v, ve).mean())
        rows.append({"variant": vname, "model": dname, "g_min": g_min, "m": m, "c": c, "t_rel": t,
                     "t_s": dev.t0_s * t, "E_delta2_programming": prog[ti][0],
                     "E_delta2_programming_drift": prog_drift[ti][0], "E_delta2": e2,
                     "share_value_part": val_part / e2, "share_checksum_cell": ck / e2,
                     "share_data_cells": (dev_part - ck) / e2})
    return rows


def device_table(cfg):
    g = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 1.0])
    rows = []
    for name, dev in MODELS.items():
        mu, sd = dev.nu_params(g)
        for i, gi in enumerate(g):
            rows.append({"model": name, "g_rel": gi, "g_uS": gi * dev.g_max_uS,
                         "sigma_prog_rel": float(dev.sigma_prog(np.array([gi]))[0]),
                         "mu_nu": float(mu[i]), "sigma_nu": float(sd[i]),
                         "q_read": float(dev.q_read(np.array([gi]))[0]),
                         "read_factor_t0": float(dev.read_factor(1.0)),
                         "t0_s": dev.t0_s, "g_max_uS": dev.g_max_uS})
    mu_p = drift_model.mu_nu(g, g_min=cfg.g_min, g_max=cfg.g_max, nu_hi=cfg.nu_hi, nu_lo=cfg.nu_lo)
    for i, gi in enumerate(g):
        # the provisional programming spread is multiplicative: g (1 + N(0, sigma_p^2))
        rows.append({"model": "provisional", "g_rel": gi, "g_uS": "",
                     "sigma_prog_rel": cfg.sigma_p * gi, "mu_nu": float(mu_p[i]),
                     "sigma_nu": "0.005-0.04", "q_read": 0.0, "read_factor_t0": "",
                     "t0_s": cfg.t0_s, "g_max_uS": ""})
    return rows


def device_drift(cfg, e9):
    """Mean and standard deviation of one device's conductance over time at six targets."""
    g = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 1.0])
    rows = []
    for name, dev in MODELS.items():
        rd = MeasuredLaw(dev, 0.0, read_noise=True)
        off = MeasuredLaw(dev, 0.0, read_noise=False)
        for t in t_grid_of(dev, e9):
            m1, v1 = rd.cell_moments(g, t)
            _, v0 = off.cell_moments(g, t)
            for i, gi in enumerate(g):
                rows.append({"model": name, "g_rel": gi, "t_rel": t, "t_s": dev.t0_s * t,
                             "mean_rel": float(m1[i]), "sd_rel": float(np.sqrt(v1[i])),
                             "sd_rel_no_read": float(np.sqrt(v0[i])), "mean_uS": float(m1[i]) * dev.g_max_uS,
                             "sd_uS": float(np.sqrt(v1[i])) * dev.g_max_uS})
    # provisional model (sigma_nu = 0.02), Monte Carlo with a fixed seed; t in units of t0
    kw = dict(g_min=cfg.g_min, g_max=cfg.g_max, nu_hi=cfg.nu_hi, nu_lo=cfg.nu_lo)
    for i, gi in enumerate(g):
        rng = np.random.default_rng(np.random.SeedSequence([e9.law_seed, 2, i]))
        g0 = np.maximum(gi * (1.0 + rng.normal(0.0, cfg.sigma_p, 200_000)), cfg.g0_floor)
        nu = np.clip(drift_model.mu_nu(g0, **kw) + rng.normal(0.0, 0.02, g0.shape), *cfg.nu_clip)
        for t in t_grid_of(MODELS["hermes1"], e9):
            G = g0 * t ** (-nu)
            rows.append({"model": "provisional", "g_rel": gi, "t_rel": t, "t_s": "",
                         "mean_rel": float(G.mean()), "sd_rel": float(G.std()),
                         "sd_rel_no_read": float(G.std()), "mean_uS": "", "sd_uS": ""})
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E9")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()

    e9 = E9Config()
    variants = VARIANTS
    if args.smoke:
        e9 = dataclasses.replace(e9, n_cal=20, n_eval=20, n_eval_main=30, n_mvm=300, n_boot=200,
                                 law_rows=20_000)
        variants = tuple((v[0], v[1], v[2], tuple(p for p in v[3] if p in ((16, 1), (8, 3))))
                         for v in VARIANTS)
    cells = [(vi, v[0], v[1], v[2], m, c) for vi, v in enumerate(variants) for (m, c) in v[3]]
    inputs = [ROOT / "experiments" / n for n in (
        "E9/E9_measured_statistics.py", "E9/E9_config.py", "E9/E9_protocol.md", "E9/E9_g1_aihwkit.py",
        "E9/independent/e9_check.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py", "E3/E3_config.py",
        "E3/E3_validity_domain_scan.py", "E1/E1_config.py")] + \
        sorted((ROOT / "src" / "pcm_drift").glob("*.py")) + \
        sorted((ROOT / "third_party" / "aihwkit_1_2_0_noise").glob("*"))
    h0 = file_hashes(inputs)
    missing = [k for k, v in h0.items() if v is None]
    if missing and not args.smoke:
        print("E9: input files missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = {"e9": json.loads(json.dumps(dataclasses.asdict(e9))), "variants": json.loads(json.dumps(variants)),
            "smoke": args.smoke}

    prev = None
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        root = run_dir.parent.parent.parent if run_dir.parent.parent.name.lower() == "results" \
            else run_dir.parent.parent
        log = io_utils.get_logger("E9", root / "logs" / "E9" / f"E9_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            diff = [k for k in h0 if prev["input_sha256"].get(k) != h0[k]]
            log.info("E9 run %s: resume refused; differs from config.json: %s", runstamp,
                     ", ".join((["plan"] if prev["plan"] != plan else []) + diff))
            return 1
        log.info("E9 run %s resumed", runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp="E9", suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger("E9", paths.logs / f"E9_{runstamp}.log")
        log.info("E9 run %s starting (smoke=%s, %d cells)", runstamp, args.smoke, len(cells))
        snap = io_utils.config_snapshot(e9, vars(args), {
            "runstamp": runstamp, "plan": plan, "pcm_drift_version": pcm_drift.__version__,
            "input_sha256": h0, "cells": cells})
        for k in ("python", "numpy", "platform"):
            snap.pop(k, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t_start = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "records").mkdir(exist_ok=True)

    for vi, vname, dname, g_min, m, c in cells:
        tag = f"{vname}_m{m}_c{c}"
        part = run_dir / "partial" / f"{tag}.json"
        if part.exists():
            log.info("cell %s: kept from an earlier segment", tag)
            continue
        rows_f, rows_s, cal_rows, rows_c, records, ok = run_cell(vi, vname, dname, g_min, m, c, e9, log)
        tmp_npz = run_dir / "records" / f"{tag}.tmp.npz"
        np.savez_compressed(tmp_npz, **records)
        tmp_npz.replace(run_dir / "records" / f"{tag}.npz")
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fpr": rows_f, "sigma": rows_s, "cal": cal_rows, "contrasts": rows_c,
                                   "ok": ok}), encoding="utf-8")
        tmp.replace(part)

    rows_f, rows_s, cal_rows, rows_c, oks = [], [], [], [], []
    for vi, vname, dname, g_min, m, c in cells:
        d = json.loads((run_dir / "partial" / f"{vname}_m{m}_c{c}.json").read_text(encoding="utf-8"))
        rows_f += d["fpr"]
        rows_s += d["sigma"]
        cal_rows += d["cal"]
        rows_c += d["contrasts"]
        oks.append(d["ok"])
    write_csv(run_dir / "fpr.csv", rows_f)
    write_csv(run_dir / "contrasts.csv", rows_c)
    write_csv(run_dir / "sigma.csv", rows_s)
    write_csv(run_dir / "calibration.csv", cal_rows)
    first, var = first_and_variant_rows(run_dir, cells, e9)
    if first:
        write_csv(run_dir / "main_first_arrays.csv", first)
    if var:
        write_csv(run_dir / "variant_contrasts.csv", var)
    comp = []
    for v in variants:
        comp += composition(v[0], v[1], v[2], MAIN_PAIR[0], MAIN_PAIR[1], e9)
    write_csv(run_dir / "composition.csv", comp)
    write_csv(run_dir / "device_table.csv", device_table(E1Config()))
    write_csv(run_dir / "device_drift.csv", device_drift(E1Config(), e9))
    log.info("written: fpr.csv (%d rows), contrasts.csv (%d), main_first_arrays.csv (%d), "
             "variant_contrasts.csv (%d), sigma.csv (%d), calibration.csv (%d), composition.csv (%d), "
             "device_table.csv, device_drift.csv", len(rows_f), len(rows_c), len(first), len(var),
             len(rows_s), len(cal_rows), len(comp))

    errs = np.array([abs(r["rel_err"]) for r in rows_s])
    zs = np.array([abs(r["rel_err"]) * r["sigma_sim"] / r["sigma_sim_se"]
                   for r in rows_s if r["sigma_sim_se"] > 0])
    n_flag = sum(1 for r in rows_s if r["flag"])
    log.info("law check (G2): |sigma_model / sigma_sim - 1| median %.4f / p90 %.4f / max %.4f; "
             "%d of %d cells above %.2f; |error| / standard error median %.2f, max %.2f",
             np.median(errs), np.percentile(errs, 90), errs.max(), n_flag, len(rows_s), e9.law_tol_rel,
             np.median(zs), zs.max())
    ok_exact = all(o["exact"] for o in oks)
    ok_win = all(o["window"] for o in oks)
    ok_fin = all(o["finite"] for o in oks)
    log.info("R2 stored cells exact at the band and the constant tolerance, every threshold factor "
             "inside the stored cells, ratio scale finite: %s",
             "PASS" if (ok_exact and ok_win and ok_fin) else "FAIL")
    for ro, md in [("ratio", "per_time"), ("direct", "per_time"), ("ratio", "per_inference"),
                   ("direct", "per_inference"), ("ratio", "off"), ("direct", "off")]:
        by = {}
        for r in rows_f:
            if r["readout"] == ro and r["read_noise"] == md:
                by.setdefault((r["variant"], r["m"], r["c"]), []).append(r)
        n_bca = sum(1 for rs in by.values() if max(x["fpr_band_hi"] for x in rs) <= e9.fpr_budget_ucb)
        n_both = sum(1 for rs in by.values()
                     if max(max(x["fpr_band_hi"], x["fpr_band_pct_hi"]) for x in rs) <= e9.fpr_budget_ucb)
        log.info("budget criterion, %s readout, read noise %s (largest two-stage upper bound of the band "
                 "rate <= %.3f): %d of %d cells (BCa), %d with the larger of the BCa and percentile bounds",
                 ro, md, e9.fpr_budget_ucb, n_bca, len(by), n_both)
    n0, n_ab, n_be, p_ab, p_be = t0_coverage([r for r in rows_f if r["readout"] == "ratio"], e9.fpr0,
                                             e9.ci_level, "fpr_band_lo", "fpr_band_hi")
    log.info("coverage at t0 (target exactly %.3f): %d of %d intervals above it (P(X >= %d) = %.3f), "
             "%d below it (P = %.3f), %.1f expected on each side", e9.fpr0, n_ab, n0, n_ab, p_ab,
             n_be, p_be, n0 * (1 - e9.ci_level) / 2)
    h1 = file_hashes(inputs)
    ok_in = h1 == (h0 if prev is None else prev["input_sha256"])
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E9 run %s complete in %.1f s; every number above traces to %s",
             runstamp, time.perf_counter() - t_start, run_dir)
    return 0 if (ok_exact and ok_win and ok_fin and ok_in) else 1


if __name__ == "__main__":
    sys.exit(main())
