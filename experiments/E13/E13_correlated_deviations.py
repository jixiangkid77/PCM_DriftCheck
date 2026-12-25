#!/usr/bin/env python3
"""E13: device deviations shared by a row, a column or the whole array; the covariance term of
the residual variance and the band's false-alarm rate with and without it.

The variance law of E2 assumes that, given the stored values, the deviations of the devices are
independent. Here a fraction f of the variance of the standard normal behind one deviation (the
drift exponent or the programming deviation) is shared by the devices of a row, of a physical
column or of the array, for the provisional model and for the main measured model. Shared
components add a covariance term to the residual variance:
  - within a row (row and array): E[x^2] R times E over the row's values of
    Var_S(sum_d a_d m_d(S)) - sum_d a_d^2 Var_S(m_d(S));
  - across rows (column): E[x]^2 R (R - 1) times sum_d a_d^2 Var_S(M_d(S));
  - across rows (array): E[x]^2 R (R - 1) times Var_S(sum_d a_d M_d(S));
where d runs over the devices of a row of the group (the two devices of the checksum value and of
every data value, a_d = +1, -1, -lambda, +lambda), m_d(S) is the device's conductance at t averaged
over its own deviations given the shared component S, and M_d(S) the same averaged over the
stored values. The band is calibrated at t0 on arrays with the same shared structure and then
follows the law that ignores the term (the law of E3.2 or E11) or the law that includes it.

Run from the project root:

    python experiments/E13/E13_correlated_deviations.py              (full run)
    python experiments/E13/E13_correlated_deviations.py --smoke      (pipeline check)
    python experiments/E13/E13_correlated_deviations.py --resume results/E13/<runstamp>

Outputs per run: results/E13/<runstamp>/{config.json, fpr.csv, contrasts.csv, laws.csv,
calibration.csv, records/<configuration>.npz, partial/<configuration>.json},
logs/E13/E13_<runstamp>.log.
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
from numpy.polynomial.hermite_e import hermegauss  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import encodings, io_utils  # noqa: E402
from pcm_drift.devices import MODELS as DEVICES  # noqa: E402
from pcm_drift.drift_model import mu_nu  # noqa: E402

from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_1_backtest_scale import LIB_MODULES, bca_interval, percentile_interval  # noqa: E402
from E3_validity_domain_scan import ENC_ID, physics_params  # noqa: E402
from E3_2_config import E32Config  # noqa: E402
from E3_2_ratio_robustness import build_laws as build_laws_prov  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E9_measured_statistics import residuals_at, streams, t_grid_of  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import bca_p, build_laws as build_laws_meas  # noqa: E402
from E8_3_rule_comparison import array_at, file_hashes, write_csv  # noqa: E402
from E13_config import MODELS, QUANTITIES, READOUTS, STRUCTURES, E13Config  # noqa: E402

LAWS = ("independent", "with_covariance")


def configurations(e13):
    out = []
    for model in MODELS:
        out.append((model, "none", "none", 0.0))
        for st in STRUCTURES:
            for q in QUANTITIES:
                for f in e13.f_grid:
                    out.append((model, st, q, f))
    return out


def tag_of(conf):
    model, st, q, f = conf
    return f"{model}__baseline" if f == 0.0 else f"{model}__{st}__{q}__f{f:g}"


def shared_field(e13, cal, a, st, q, R, P):
    """Shared standard normal components of one array: per row (R,), per physical column (P,), or one."""
    if st == "none":
        return None
    br = e13.branch_cal if cal else e13.branch_eval
    rng = np.random.default_rng(np.random.SeedSequence([e13.seed_base, br, a, STRUCTURES.index(st),
                                                        QUANTITIES.index(q)]))
    if st == "row":
        return rng.standard_normal(R)
    if st == "column":
        return rng.standard_normal(P)
    return float(rng.standard_normal())


def mix(x, scale, f, s):
    """x = scale z with z standard normal; the same deviation with a shared fraction f of its variance."""
    if f == 0.0 or s is None:
        return x
    return math.sqrt(1.0 - f) * x + scale * math.sqrt(f) * s


class SharedRng:
    """A numpy Generator for encodings.build_diff whose normal draws of one quantity carry a shared
    component. build_diff draws, in this order: the programming deviations of the array (R x P), the
    exponents (R x P), the programming deviation of the reference cell and its exponent (scalars)."""

    def __init__(self, rng, f, q, s_main, s_ref, shape):
        self.rng, self.f, self.qi, self.s_main, self.s_ref, self.shape = rng, f, QUANTITIES.index(q) if q in QUANTITIES else -1, s_main, s_ref, shape
        self.n = 0

    def normal(self, loc=0.0, scale=1.0, size=None):
        x = self.rng.normal(loc, scale, size)
        k = self.n
        self.n += 1
        want = (0, 1) if self.qi == -1 else ((0, 2) if QUANTITIES[self.qi] == "prog" else (1, 3))
        expect = self.shape if k < 2 else ()
        if np.shape(x) != expect or loc != 0.0:
            raise RuntimeError("unexpected draw order in the array builder")
        if self.qi >= 0 and k in want:
            s = self.s_main if k < 2 else self.s_ref
            x = mix(x, scale, self.f, s)
        return x

    def __getattr__(self, name):
        return getattr(self.rng, name)


def build_prov(conf, a, cal, cfg, e3, e31, e13, N):
    """E3.1's array (build_array) with the shared component in one quantity."""
    model, st, q, f = conf
    sig, m, c = e13.sigma_nu, e13.m, e13.c
    si, mi, ci = e3.sigma_nu_grid.index(sig), e3.m_grid.index(m), e3.c_grid.index(c)
    dev_b = e31.branch_cal_device if cal else e31.branch_eval_device
    in_b = e31.branch_cal_inputs if cal else e31.branch_eval_inputs
    dev = np.random.default_rng(np.random.SeedSequence([e3.seed_base, dev_b, a, ENC_ID["b"], si, mi, ci]))
    W = np.clip(dev.normal(0.0, cfg.w_sigma, (cfg.R, cfg.C)), -1.0, 1.0)
    K = cfg.C // m
    P = 2 * (cfg.C + K)
    S = shared_field(e13, cal, a, st, q, cfg.R, P)
    if S is None:
        s_main = s_ref = None
    elif st == "row":
        s_main, s_ref = S[:, None], None
    elif st == "column":
        s_main, s_ref = S[None, :], None
    else:
        s_main = s_ref = S
    rng = SharedRng(dev, f, q, s_main, s_ref, (cfg.R, P))
    state, layout = encodings.build("b", W, m, sig, rng, cfg, lam_scale=c)
    if rng.n != 4:
        raise RuntimeError("unexpected number of draws in the array builder")
    X = np.random.default_rng(np.random.SeedSequence([e3.seed_base, in_b, a])).random((N, cfg.R))
    return state, layout, X


def build_meas(conf, a, cal, e9, e13, dev, g_min, N):
    """E9's array (build) with the shared component in one quantity; the read and inference streams."""
    model, st, q, f = conf
    m, c = e13.m, e13.c
    branch = e9.branch_cal if cal else e9.branch_eval
    rd, rr, ri, rin = streams(e9, branch, m, c, a)
    R, C, K = e9.R, e9.C, e9.C // m
    W = np.clip(rd.normal(0.0, e9.w_sigma, (R, C)), -1.0, 1.0)
    U = np.clip((c / m) * W.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
    V = np.concatenate([W, U], axis=1)
    gt_p = g_min + (1.0 - g_min) * np.maximum(V, 0.0)
    gt_n = g_min + (1.0 - g_min) * np.maximum(-V, 0.0)
    xi_p, xi_n, ze_p, ze_n = rd.standard_normal((4, R, C + K))
    x_ref, z_ref = rd.standard_normal(2)
    S = shared_field(e13, cal, a, st, q, R, 2 * (C + K))
    if S is not None and f > 0.0:
        if st == "row":
            sp = sn = S[:, None]
        elif st == "column":
            sp, sn = S[None, :C + K], S[None, C + K:]
        else:
            sp = sn = S
        if q == "prog":
            xi_p, xi_n = mix(xi_p, 1.0, f, sp), mix(xi_n, 1.0, f, sn)
            if st == "array":
                x_ref = mix(x_ref, 1.0, f, S)
        else:
            ze_p, ze_n = mix(ze_p, 1.0, f, sp), mix(ze_n, 1.0, f, sn)
            if st == "array":
                z_ref = mix(z_ref, 1.0, f, S)
    arr = {"gp": dev.program(gt_p, xi_p), "gn": dev.program(gt_n, xi_n),
           "nup": dev.drift_nu(gt_p, ze_p), "nun": dev.drift_nu(gt_n, ze_n),
           "gr": float(dev.program(np.array(e9.g_ref), x_ref)), "nur": float(dev.drift_nu(np.array(e9.g_ref), z_ref)),
           "X": rin.random((N, R))}
    return arr, rr, ri


# ---------------------------------------------------------------------------
# the covariance term
# ---------------------------------------------------------------------------

def device_table(model, q, f, t, g_grid, e13, cfg, dev, sig):
    """m(g, S) on the target grid (n_g, n_S): the conductance at t averaged over the device's own
    deviations, given the shared component S at the Gauss-Hermite nodes."""
    xs, ws = hermegauss(e13.n_gh_shared)
    xd, wd = hermegauss(e13.n_gh_device)
    wd = wd / wd.sum()
    E1, E2 = np.meshgrid(xd, xd, indexing="ij")                       # programming, exponent
    W2 = np.outer(wd, wd).ravel()
    e1, e2 = E1.ravel(), E2.ravel()
    shape = (len(g_grid), len(xs), len(e1))
    g = np.broadcast_to(g_grid[:, None, None], shape)
    S = xs[None, :, None]
    a1 = np.broadcast_to(math.sqrt(1.0 - f) * e1[None, None, :] + math.sqrt(f) * S if q == "prog" else e1[None, None, :],
                         shape)
    a2 = np.broadcast_to(math.sqrt(1.0 - f) * e2[None, None, :] + math.sqrt(f) * S if q == "nu" else e2[None, None, :],
                         shape)
    if model == "provisional":
        g0 = np.maximum(g * (1.0 + cfg.sigma_p * a1), cfg.g0_floor) if cfg.prog_spread else g
        nu = np.clip(mu_nu(g0, g_min=cfg.g_min, g_max=cfg.g_max, nu_hi=cfg.nu_hi, nu_lo=cfg.nu_lo) + sig * a2,
                     cfg.nu_clip[0], cfg.nu_clip[1])
        G = g0 * np.power(float(t), -nu)
    else:
        gp = dev.program(g, a1)
        nu = dev.drift_nu(g, a2)
        G = gp if t <= 1.0 else gp * np.power(float(t), -nu)
    return (G * W2[None, None, :]).sum(axis=2), ws / ws.sum()


def covariance_terms(model, q, f, t_grid, e13, cfg, dev, sig, g_min, w_sigma, R):
    """Per t: the within-row term C_row (per row, averaged over the values) and the across-row terms of the
    column and array structures (per pair of rows); see the module docstring."""
    m, c = e13.m, e13.c
    lam = c / m
    rng = np.random.default_rng(np.random.SeedSequence([e13.law_seed, MODELS.index(model)]))
    w = np.clip(rng.normal(0.0, w_sigma, (e13.n_rows_law, m)), -1.0, 1.0)
    u = np.clip(lam * w.sum(axis=1), -1.0, 1.0)
    s_d = 1.0 - g_min
    tg = {"ck+": g_min + s_d * np.maximum(u, 0.0), "ck-": g_min + s_d * np.maximum(-u, 0.0),
          "d+": g_min + s_d * np.maximum(w, 0.0), "d-": g_min + s_d * np.maximum(-w, 0.0)}
    g_grid = np.unique(np.concatenate([np.linspace(g_min, 1.0, e13.n_g_grid), [g_min]]))
    out = {"row": [], "column": [], "array": []}
    for t in t_grid:
        tab, wS = device_table(model, q, f, t, g_grid, e13, cfg, dev, sig)
        nS = tab.shape[1]
        mdev = {k_: np.stack([np.interp(v.ravel(), g_grid, tab[:, j]).reshape(v.shape) for j in range(nS)], axis=-1)
                for k_, v in tg.items()}                                  # (..., nS)
        T = mdev["ck+"] - mdev["ck-"] - lam * (mdev["d+"] - mdev["d-"]).sum(axis=1)   # (rows, nS)

        def var_s(F):
            mu = (F * wS).sum(axis=-1)
            return (F * F * wS).sum(axis=-1) - mu * mu

        self_var = var_s(mdev["ck+"]) + var_s(mdev["ck-"]) + lam ** 2 * (var_s(mdev["d+"]) + var_s(mdev["d-"])).sum(axis=1)
        c_row = float((var_s(T) - self_var).mean())
        M = {k_: v.reshape(-1, nS).mean(axis=0) for k_, v in mdev.items()}
        c_col = float(var_s(M["ck+"]) + var_s(M["ck-"]) + m * lam ** 2 * (var_s(M["d+"]) + var_s(M["d-"])))
        c_arr = float(var_s(M["ck+"] - M["ck-"] - lam * m * (M["d+"] - M["d-"])))
        out["row"].append(c_row)
        out["column"].append(c_col)
        out["array"].append(c_arr)
    return {k_: np.asarray(v) for k_, v in out.items()}


def law_with_term(sig_d, terms, st, R):
    """sigma_r^2 with the covariance term: E[x^2] = 1/3 and E[x]^2 = 1/4 for uniform inputs."""
    add = np.zeros_like(sig_d)
    if st in ("row", "array"):
        add = add + (R / 3.0) * terms["row"]
    if st == "column":
        add = add + (R * (R - 1) / 4.0) * terms["column"]
    if st == "array":
        add = add + (R * (R - 1) / 4.0) * terms["array"]
    return np.sqrt(np.maximum(sig_d ** 2 + add, 0.0))


# ---------------------------------------------------------------------------
# one configuration
# ---------------------------------------------------------------------------

def run_configuration(conf, ctx, e13, log):
    tc0 = time.perf_counter()
    model, st, q, f = conf
    P = ctx[model]
    t_grid, N, K, R = P["t_grid"], P["N"], P["K"], P["R"]
    T = len(t_grid)
    n_cal, n_eval = e13.n_cal, e13.n_eval
    sig_d = P["sig_d"]
    if f == 0.0:
        terms = {k_: np.zeros(T) for k_ in ("row", "column", "array")}
        sig_c = sig_d.copy()
    else:
        terms = covariance_terms(model, q, f, t_grid, e13, P["cfg"], P["dev"], e13.sigma_nu, P["g_min"], P["w_sigma"], R)
        sig_c = law_with_term(sig_d, terms, st, R)
    kap = sig_c / sig_d
    rho = {("independent", ro): P["rho"][ro] for ro in READOUTS}
    rho[("with_covariance", "direct")] = P["rho"]["direct"] * kap / kap[0]
    # the ratio readout divides every conductance by the reference cell's drift: an exponent shared by the
    # whole array, the reference cell included, cancels there, so the ratio law keeps its form
    rho[("with_covariance", "ratio")] = P["rho"]["ratio"] * (1.0 if (st == "array" and q == "nu") else kap / kap[0])

    def stats(a, cal, tis):
        """(r, s) per time point index in tis: residuals of the direct readout (one read state per time point
        for the measured model) and the ratio scale."""
        out = {}
        if model == "provisional":
            state, layout, X = build_prov(conf, a, cal, P["cfg"], P["e3"], P["e31"], e13, N)
            for ti in tis:
                d = array_at(state, layout, X, t_grid[ti], P["cfg"])
                out[ti] = (d["r"], d["s"])
        else:
            arr, rr, ri = build_meas(conf, a, cal, P["e9"], e13, P["dev"], P["g_min"], N)
            g0r = None
            for ti in range(max(tis) + 1):
                res, gr_read, _ = residuals_at(arr, P["dev"], t_grid[ti], e13.m, e13.c, P["e9"], rr, ri)
                if ti == 0:
                    g0r = gr_read
                if ti in tis:
                    out[ti] = (res["per_time"], g0r / gr_read)
        return out

    vals = []
    for a in range(n_cal):
        r, s = stats(a, True, [0])[0]
        vals.append(np.abs(r).ravel())
    theta0 = float(np.quantile(np.concatenate(vals), 1.0 - e13.fpr0))
    del vals
    cnt = {(lw_, ro): np.zeros((n_eval, T, K), np.int32) for lw_ in LAWS for ro in READOUTS}
    s2 = {ro: np.zeros((n_eval, T)) for ro in READOUTS}                # sums of z^2 per array and t
    tis = list(range(T))
    for a in range(n_eval):
        st_a = stats(a, False, tis)
        for ti in tis:
            r, s = st_a[ti]
            for ro in READOUTS:
                z = s * r if ro == "ratio" else r
                az = np.abs(z)
                s2[ro][a, ti] = float((z * z).sum())
                for lw_ in LAWS:
                    cnt[(lw_, ro)][a, ti] = (az > theta0 * rho[(lw_, ro)][ti]).sum(axis=0)
    w_all = P["we_all"][:, :n_eval]
    rows_f, rows_c, rows_l = [], [], []
    den = float(N * K)
    base = {"model": model, "structure": st, "quantity": q, "f": f, "n_cal": n_cal, "n_eval": n_eval}
    est = {}
    for lw_ in LAWS:
        for ro in READOUTS:
            c_ = cnt[(lw_, ro)].sum(axis=2).astype(np.float64)                 # (n_eval, T)
            e_ = c_.sum(axis=0) / (n_eval * den)
            bt = (w_all @ c_) / (w_all.sum(axis=1)[:, None] * den)
            jk = (c_.sum(axis=0)[None, :] - c_) / ((n_eval - 1) * den)
            est[(lw_, ro)] = (c_, e_, bt, jk)
            for ti, t in enumerate(t_grid):
                lo, hi = percentile_interval(bt[:, ti], P["ci_level"])
                pa = c_[:, ti] / den
                rows_f.append({**base, "readout": ro, "law": lw_, "t_rel": t, "threshold": theta0 * rho[(lw_, ro)][ti],
                               "fpr": float(e_[ti]), "fpr_lo": lo, "fpr_hi": hi,
                               "array_fpr_p50": float(np.percentile(pa, 50)), "array_fpr_p90": float(np.percentile(pa, 90)),
                               "array_fpr_max": float(pa.max()), "share_arrays_above_0.015": float((pa > 0.015).mean()),
                               "interval": "eval_only_threshold_fixed"})
    for ro in READOUTS:
        ca, ea, ba, ja = est[("with_covariance", ro)]
        cb, eb, bb, jb = est[("independent", ro)]
        for ti, t in enumerate(t_grid):
            d_ = float(ea[ti] - eb[ti])
            bd = ba[:, ti] - bb[:, ti]
            jj = [ja[:, ti] - jb[:, ti]]
            lo, hi = bca_interval(bd, d_, jj, P["ci_level"])
            rows_c.append({**base, "readout": ro, "t_rel": t, "with_covariance": float(ea[ti]), "independent": float(eb[ti]),
                           "diff": d_, "diff_lo": lo, "diff_hi": hi, "p_bca": bca_p(bd, d_, jj),
                           "interval": "eval_only_threshold_fixed"})
    for ti, t in enumerate(t_grid):
        emp = {ro: math.sqrt(s2[ro][:, ti].sum() / (n_eval * N * K)) for ro in READOUTS}
        rows_l.append({**base, "t_rel": t, "sigma_law_independent": float(sig_d[ti]), "sigma_law_with_covariance": float(sig_c[ti]),
                       "term_row": float(terms["row"][ti]), "term_column": float(terms["column"][ti]),
                       "term_array": float(terms["array"][ti]), "sigma_empirical_direct": emp["direct"],
                       "sigma_empirical_ratio": emp["ratio"],
                       "error_independent": float(sig_d[ti] / emp["direct"] - 1.0),
                       "error_with_covariance": float(sig_c[ti] / emp["direct"] - 1.0),
                       "rho_with_covariance_direct": float(rho[("with_covariance", "direct")][ti]),
                       "rho_with_covariance_ratio": float(rho[("with_covariance", "ratio")][ti])})
    records = {"t_rel": np.asarray(t_grid), "theta0": np.float64(theta0), "sigma_law_independent": sig_d,
               "sigma_law_with_covariance": sig_c, **{f"term_{k_}": v_ for k_, v_ in terms.items()}}
    for (lw_, ro), v_ in cnt.items():
        records[f"{lw_}__{ro}__cnt"] = v_
    for ro in READOUTS:
        records[f"sum_z2__{ro}"] = s2[ro]
    ok_id = True
    if f == 0.0 or q == "nu":
        ok_id &= all(np.array_equal(cnt[("independent", ro)][:, 0], cnt[("with_covariance", ro)][:, 0]) for ro in READOUTS)
    if f == 0.0:
        ok_id &= all(np.array_equal(cnt[("independent", ro)], cnt[("with_covariance", ro)]) for ro in READOUTS)
    last = len(t_grid) - 1
    log.info("config %s: theta0 %.8g; false-alarm rate at t/t0 %g, ratio / direct: independent law %.4f / %.4f, with "
             "the covariance term %.4f / %.4f; law error at the last t, independent %+.3f, with the term %+.3f; %.1f s",
             tag_of(conf), theta0, t_grid[last], est[("independent", "ratio")][1][last],
             est[("independent", "direct")][1][last], est[("with_covariance", "ratio")][1][last],
             est[("with_covariance", "direct")][1][last], rows_l[last]["error_independent"],
             rows_l[last]["error_with_covariance"], time.perf_counter() - tc0)
    cal_rows = [{**base, "theta0": theta0}]
    return rows_f, rows_c, rows_l, cal_rows, records, {"identities": bool(ok_id)}


def reproduce(run_dir, e13, ctx, log):
    """R0: the baselines (f = 0) equal E3.1 (provisional, ratio readout), E3.2 (provisional, direct readout) and
    E11 (measured, one read state per time point, both readouts): thresholds and counts per array, group and t."""
    ok, n = True, 0
    tp = ctx["provisional"]["t_grid"]
    mine = np.load(run_dir / "records" / "provisional__baseline.npz")
    ne = mine["independent__ratio__cnt"].shape[0]
    f31 = ROOT / "results" / "E3.1" / e13.r0_e31_run / "counts" / f"b_s{e13.sigma_nu:g}_m16_c1_ratio.npz"
    f32 = ROOT / "results" / "E3.2" / "20261220_1145" / "records" / f"b_s{e13.sigma_nu:g}_m16_c1_ratio.npz"
    f11 = ROOT / "results" / "E11" / e13.r0_e11_run / "records" / f"{E11_VARIANTS[0][0]}.npz"
    miss = [str(x.relative_to(ROOT)) for x in (f31, f32, f11) if not x.exists()]
    if miss:
        log.info("R0 reproduction: NOT RUN (records not found: %s)", ", ".join(miss))
        return 0, False
    z31 = np.load(f31)
    same = np.array_equal(mine["independent__ratio__cnt"], z31["cnt"][:ne, :len(tp)])
    ok &= bool(same)
    n += 1
    log.info("R0 provisional baseline, ratio readout, against E3.1 %s: counts %s", e13.r0_e31_run, "equal" if same else "DIFFER")
    z32 = np.load(f32)
    same = np.array_equal(mine["independent__direct__cnt"], z32["band_direct__cnt"][:ne])
    ok &= bool(same)
    n += 1
    log.info("R0 provisional baseline, direct readout, against E3.2 20261220_1145: counts %s", "equal" if same else "DIFFER")
    mm = np.load(run_dir / "records" / "hermes1__baseline.npz")
    z11 = np.load(f11)
    for ro in READOUTS:
        same = np.array_equal(mm[f"independent__{ro}__cnt"], z11[f"per_time__band_{ro}__cnt"][:ne]) and \
            float(mm["theta0"]) == float(z11[f"per_time__band_{ro}__theta"])
        ok &= bool(same)
        n += 1
        log.info("R0 measured baseline, %s readout, against E11 %s (one read state per time point): threshold and "
                 "counts %s", ro, e13.r0_e11_run, "equal" if same else "DIFFER")
    return n, ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E13")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()

    cfg, e3, e31, e32, e9, e11, e13 = E1Config(), E3Config(), E31Config(), E32Config(), E9Config(), E11Config(), E13Config()
    dev = DEVICES[E11_VARIANTS[0][1]]
    tg_prov = list(e3.t_rel_grid)
    tg_meas = list(t_grid_of(dev, e9))
    if args.smoke:
        e31 = dataclasses.replace(e31, n_mvm=300, n_boot=200)
        e9 = dataclasses.replace(e9, n_mvm=300, n_boot=200, law_rows=40_000)
        e32 = dataclasses.replace(e32, n_ref_mc=20_000)
        e11 = dataclasses.replace(e11, n_group_cal=300, n_ref_mc=20_000, law_rows=40_000)
        e13 = dataclasses.replace(e13, n_cal=20, n_eval=12, f_grid=(0.3,), n_rows_law=5_000)
        tg_prov = [1.0, 1e2, 1e4, 1e8]
        tg_meas = [1.0, 1e2, 1e4, 1e6]
    confs = configurations(e13)
    inputs = [ROOT / "experiments" / n for n in (
        "E13/E13_correlated_deviations.py", "E13/E13_config.py", "E13/E13_protocol.md", "E13/independent/e13_check.py",
        "E8.3/E8_3_rule_comparison.py", "E8.3/E8_3_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py",
        "E10/E10_detection_bound.py", "E10/E10_config.py", "E9/E9_measured_statistics.py", "E9/E9_config.py",
        "E3.2/E3_2_ratio_robustness.py", "E3.2/E3_2_config.py", "E3.1/E3_1_backtest_scale.py",
        "E3.1/E3_1_config.py", "E3/E3_config.py",
        "E3/E3_validity_domain_scan.py", "E1/E1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E13: input files missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = {k_: json.loads(json.dumps(dataclasses.asdict(v_))) for k_, v_ in
            (("e31", e31), ("e32", e32), ("e9", e9), ("e11", e11), ("e13", e13))}
    plan.update({"t_grid_provisional": tg_prov, "t_grid_measured": tg_meas, "configurations": [list(x) for x in confs],
                 "smoke": args.smoke})
    prev = None
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        log = io_utils.get_logger("E13", ROOT / "logs" / "E13" / f"E13_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            log.info("E13 run %s: resume refused; the plan or an input file differs from config.json", runstamp)
            return 1
        log.info("E13 run %s resumed", runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp="E13", suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger("E13", paths.logs / f"E13_{runstamp}.log")
        log.info("E13 run %s starting (smoke=%s, %d configurations)", runstamp, args.smoke, len(confs))
        snap = io_utils.config_snapshot(e13, vars(args), {"runstamp": runstamp, "plan": plan,
                                                          "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t_start = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "records").mkdir(exist_ok=True)

    ctx = {}
    for mi, model in enumerate(MODELS):
        brng = np.random.default_rng(np.random.SeedSequence([e13.seed_base, e13.branch_bootstrap, mi]))
        if model == "provisional":
            p = physics_params(cfg)
            lw = build_laws_prov((e13.sigma_nu, e13.m, e13.c), e3, e32, p, tg_prov)
            ctx[model] = {"t_grid": tg_prov, "N": e31.n_mvm, "K": cfg.C // e13.m, "R": cfg.R, "cfg": cfg, "e3": e3,
                          "e31": e31, "dev": None, "g_min": cfg.g_min, "w_sigma": cfg.w_sigma,
                          "rho": {"ratio": np.asarray(lw["base"]["band_ratio"]), "direct": np.asarray(lw["base"]["band_direct"])},
                          "sig_d": np.asarray(lw["sig_abs"]["band_direct"], float), "ci_level": e31.ci_level, "n_boot": e31.n_boot}
        else:
            lw = build_laws_meas(0, E11_VARIANTS[0], e9, e11, tg_meas)
            ctx[model] = {"t_grid": tg_meas, "N": e9.n_mvm, "K": e9.C // e13.m, "R": e9.R, "cfg": cfg, "e9": e9,
                          "dev": dev, "g_min": E11_VARIANTS[0][2], "w_sigma": e9.w_sigma,
                          "rho": {"ratio": np.asarray(lw["base"][("band_ratio", "per_time")]),
                                  "direct": np.asarray(lw["base"][("band_direct", "per_time")])},
                          "sig_d": np.asarray(lw["sig_abs"][("band_direct", "per_time")], float), "ci_level": e9.ci_level,
                          "n_boot": e9.n_boot}
        nb = ctx[model]["n_boot"]
        ctx[model]["we_all"] = np.stack([np.bincount(brng.integers(0, e13.n_eval, e13.n_eval), minlength=e13.n_eval)
                                         for _ in range(nb)]).astype(np.float64)
        log.info("laws of the %s model built", model)
    for conf in confs:
        tag = tag_of(conf)
        part = run_dir / "partial" / f"{tag}.json"
        if part.exists():
            log.info("config %s: kept from an earlier segment", tag)
            continue
        rows_f, rows_c, rows_l, cal_rows, records, ok = run_configuration(conf, ctx, e13, log)
        tmp = run_dir / "records" / f"{tag}.tmp.npz"
        np.savez_compressed(tmp, **records)
        tmp.replace(run_dir / "records" / f"{tag}.npz")
        tmpj = part.with_suffix(".tmp")
        tmpj.write_text(json.dumps({"fpr": rows_f, "contrasts": rows_c, "laws": rows_l, "cal": cal_rows, "ok": ok}),
                        encoding="utf-8")
        tmpj.replace(part)
    agg = {k_: [] for k_ in ("fpr", "contrasts", "laws", "cal")}
    oks = []
    for conf in confs:
        d = json.loads((run_dir / "partial" / f"{tag_of(conf)}.json").read_text(encoding="utf-8"))
        for k_ in agg:
            agg[k_] += d[k_]
        oks.append(d["ok"]["identities"])
    write_csv(run_dir / "fpr.csv", agg["fpr"])
    write_csv(run_dir / "contrasts.csv", agg["contrasts"])
    write_csv(run_dir / "laws.csv", agg["laws"])
    write_csv(run_dir / "calibration.csv", agg["cal"])
    log.info("written: fpr.csv (%d rows), contrasts.csv (%d), laws.csv (%d), calibration.csv (%d)", len(agg["fpr"]),
             len(agg["contrasts"]), len(agg["laws"]), len(agg["cal"]))
    for model in MODELS:
        rs = [r for r in agg["laws"] if r["model"] == model]
        log.info("laws, %s model: largest |error| of the independent law %.3f, of the law with the covariance term %.3f "
                 "(direct readout, every configuration and t)", model, max(abs(r["error_independent"]) for r in rs),
                 max(abs(r["error_with_covariance"]) for r in rs))
    ok_id = all(oks)
    log.info("R1 identities (f = 0: the two laws equal; a shared exponent: equal at t0): %s", "PASS" if ok_id else "FAIL")
    ok_r0 = True
    if args.smoke:
        log.info("R0 reproduction of E3.1, E3.2 and E11: not applicable to a smoke run")
    else:
        n_r0, ok_r0 = reproduce(run_dir, e13, ctx, log)
        log.info("R0 reproduction of E3.1, E3.2 and E11 (%d comparisons): %s", n_r0, "PASS" if (ok_r0 and n_r0) else "FAIL")
        ok_r0 = ok_r0 and n_r0 > 0
    h1 = file_hashes(inputs)
    ok_in = h1 == (h0 if prev is None else prev["input_sha256"])
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E13 run %s complete in %.1f s; every number above traces to %s", runstamp, time.perf_counter() - t_start,
             run_dir)
    return 0 if (ok_id and ok_r0 and ok_in) else 1


if __name__ == "__main__":
    sys.exit(main())
