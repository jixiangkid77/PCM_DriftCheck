#!/usr/bin/env python3
"""E10 check R3: an independent check of one E10 run.

Written from experiments/E10/E10_protocol.md alone, with the plan values of the run (its
config.json; experiments/E10/E10_config.py for the lists of cases and designs and the full-size
plan), the device models of src/pcm_drift/devices.py, pcm_drift.model.cell_moments and
pcm_drift.drift_model.mu_nu with the parameters of
E3_validity_domain_scan.physics_params(E1Config()) for the provisional model, and the array
weights drawn as E9 draws its evaluation arrays. The experiment code is not read or imported.

Checks (one run directory, full or smoke):
  1  run folder: plan of config.json against E10_config and the protocol constants; the row
     set of every CSV; partial/<job>.json rows equal to the CSV rows; the copies of one
     quantity in two files equal (alpha.csv and design.csv against dmin.csv);
  2  exact recomputation from the definitions (relative 1e-6 for powers, spreads, shifts and
     interpolated d_min, 1e-4 for d_min from bisection; floor/inf flags equal):
     sigma_rows.csv; delta and the Gaussian columns of known.csv (same rows and all rows);
     the Gaussian d_min of dmin.csv (all rows, same rows by bisection and on the shift grid,
     finite-observation rows), p_gauss_at1, the column error and the pair spread, the
     finite-observation d_min; obs.csv; reference.csv (rho, conditional spread ratio,
     reference and two-read-state powers and d_min); the mean absolute shift and the
     one-sided Gaussian power of stuck.csv, and its near_alpha flag;
  3  the row law rebuilt as the protocol specifies it (paired device samples, a table of 161
     values of |v|, every pair binned at the scale it is used at, exact data part), with
     device seeds of its own (branch 164 in place of 64; 10^6 device pairs per time point),
     a grid of its own (spacing sigma_med / 50, a wider range) and its own convolutions, for
     hermes1 (one read and no read), hermes1_gmin0 and prov_s0.02 at three time points each
     (t/t0 = 1, 10^3, 10^6 and 1, 10^4, 10^8; the first, middle and last point of a shorter
     grid) and for three design measures of hermes1 (m = 4, k = 4, m = 16 digital) at the
     last time point: the bound at full scale and the worst-position bound of dmin.csv and
     p_law of stuck.csv within 0.01 absolute or 5 % relative, the d_min of the bound within
     5 % relative, the spread of the row law against sigma_i (law_sd_dev_max and _mean)
     within 0.01; for two points of the spacing check the bound with 161 and with 321 table
     values (other seeds) against conv.csv within 0.01 absolute or 5 % relative; listed for
     information: the bound on the shift grid (known.csv), the alpha grid (alpha.csv) and the
     spread of the rebuild between two device seeds for one job;
  4  the overhead columns of design.csv from the formulas of the protocol; the criterion of
     every check.csv row and every conv.csv row recomputed from its own columns.

Readings of the protocol where it leaves a choice (stated so that a mismatch can be traced):
  - measured device moments: the formulas of the E9 law, m1 = E[g_p] E[tau^-nu] and
    m2 = E[g_p^2 (1 + q(g_p)^2 F^2)] E[tau^-2nu], so the zero clamp of a read is not applied
    in the moments (it is applied to the sampled devices of the row law); the mean that
    centers a sampled device is m1 interpolated linearly on the 2001 targets;
  - provisional device samples: the programming and drift rows of each set of normals;
  - p_gauss_at1, col_sd_p50, pair_sd_p50 and sigma_rows.csv: every row and group (every data
    entry) of the first n_arrays_gauss arrays; sigma_ratio_p50: median of
    sqrt(Var(D_i(t) | D_i(t1))) / sigma_i(t);
  - law_sd_dev_max: the largest |sd_law / sigma_i - 1| over the rows; law_sd_dev_mean: the
    mean of sd_law / sigma_i - 1 (signed);
  - criterion of check.csv: binomial standard errors at the nominal value (pooled shares,
    false-alarm rates; for the strata with the stratum's count) or at the computed power
    (stuck-at rates, with n_values; every row of the reference design, either read setting);
    "5 %" of a stratum share is 5 % of its nominal value;
  - conv.csv: rel_change = p_law_half_spacing / p_law_table - 1 (the change of the bound
    when the spacing is halved), criterion |rel_change| <= conv_tol;
  - overhead of a digital checksum: no extra analog cells and no ADC conversion.

Usage (from the repository root):
  python3 -B experiments/E10/independent/e10_check.py --run results/E10/<runstamp>
         [--n-dev N] [--no-law]
The report is printed and written to <run>/independent_check.txt.
Exit status 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import os

# One BLAS thread: the thread counts must be set before numpy loads its BLAS.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]

from pcm_drift import drift_model, model  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E10_config import DESIGNS, MODEL_CASES, E10Config  # noqa: E402

# ----------------------------------------------------------------------------------------
# what the protocol fixes
# ----------------------------------------------------------------------------------------
TOL_POW = 1e-6          # powers, spreads, shifts, interpolated d_min (relative)
TOL_DMIN = 1e-4         # d_min from bisection (relative)
LAW_ABS, LAW_REL = 0.01, 0.05       # rebuilt row law: bound at full scale, stuck-at bound
LAW_DMIN_REL = 0.05                 # rebuilt row law: d_min
LAW_SD_ABS = 0.01                   # rebuilt row law: relative spread of the law against sigma_i
BISECT_LO, BISECT_HI = 1e-5, 1e4    # d_min of the Gaussian values: range of delta
QUANTILES = (0.005, 0.005, 0.0005, 0.0005)   # pooled tail shares of the simulation check
STUCK_DEVICES = ("checksum_pos", "checksum_neg", "data_pos", "data_neg")
CHECK_STUCK = (("checksum_pos", "g_min"), ("data_pos", "g_max"))
PROTOCOL_CONST = dict(seed_base=20261224, branch_table=64, branch_obs=62, branch_stuck=65,
                      branch_check=63, e9_seed_base=20261220, e9_branch_eval=41, alpha=0.01,
                      alphas=[1e-4, 1e-3, 1e-2, 0.05, 0.1], target_power=0.9,
                      n_obs=[1, 5, 20, 64, 128], n_z=1601, z_max=8.0, n_v=4001,
                      dx_per_sigma=40.0, half_range_sigma=12.0, window_sigma=12.0, cap_sigma=15.0,
                      stuck_range=1.2, n_v_table=321, check_alphas=[0.01, 0.001], check_z=4.0,
                      check_rel_tol=0.05, check_strata=[0.05, 0.1, 0.2], check_z_strata=4.5,
                      conv_tol=0.01, m=16, c=1)

# the rebuilt row law: an own seed branch and an own grid
BRANCH_OWN = 164
BRANCH_OWN_REPLICATE = 165          # a second seed for one job: Monte Carlo spread of the rebuild
OWN_DX_PER_SIGMA = 50.0             # grid spacing sigma_med / 50 (the run: / 40)
OWN_MARGIN_SIGMA = 2.0              # extra half-range in units of the largest spread
REBUILD = (("hermes1", ("one_read", "no_read"), (1.0, 1e3, 1e6)),
           ("hermes1_gmin0", ("one_read",), (1.0, 1e3, 1e6)),
           ("prov_s0.02", ("one_read",), (1.0, 1e4, 1e8)))
REBUILD_DESIGNS = ("m4_c1", "m16_c1_k4", "m16_c1_digital")   # hermes1, last time point
REBUILD_CONV = (2, 5)               # points of the spacing check rebuilt (hermes1_gmin0 t0, prov_s0.02)


# ----------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------
def reldev(a, b):
    """Elementwise |a - b| / max(|a|, |b|); 0 where equal (also both nan), inf for one nan."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
    r = np.where(a == b, 0.0, r)
    na, nb = np.isnan(a), np.isnan(b)
    r = np.where(na & nb, 0.0, r)
    r = np.where(na ^ nb, np.inf, r)
    return r


class Checker:
    """Collects the largest deviation of every named check."""

    def __init__(self):
        self.items = {}

    def _item(self, name, kind, tol=None):
        if name not in self.items:
            self.items[name] = dict(kind=kind, tol=tol, n=0, bad=0, dev=0.0, where="", info="")
        return self.items[name]

    def rel(self, name, mine, ref, tol, where=""):
        it = self._item(name, "rel", tol)
        mine = np.atleast_1d(np.asarray(mine, dtype=float))
        ref = np.atleast_1d(np.asarray(ref, dtype=float))
        if mine.shape != ref.shape:
            it["bad"] += 1
            it["dev"] = np.inf
            it["where"] = f"{where} shape {mine.shape} vs {ref.shape}"
            return
        d = reldev(mine, ref).ravel()
        it["n"] += d.size
        if d.size == 0:
            return
        nb = int(np.count_nonzero(d > tol))
        it["bad"] += nb
        k = int(np.argmax(d))
        if d[k] > it["dev"] or (nb and not it["where"]):
            it["dev"] = float(d[k])
            it["where"] = where
            it["info"] = f"{mine[k]:.10g} vs {ref[k]:.10g}"

    def absdiff(self, name, mine, ref, tol, where=""):
        it = self._item(name, "abs", tol)
        it["n"] += 1
        d = abs(mine - ref) if (np.isfinite(mine) and np.isfinite(ref)) else np.inf
        if d > tol:
            it["bad"] += 1
        if d > it["dev"] or (d > tol and not it["where"]):
            it["dev"] = d
            it["where"] = where
            it["info"] = f"{mine:.4g} vs {ref:.4g}"

    def dmin(self, name, mine, mflag, ref_val, ref_flag, tol, where=""):
        """d_min with its flag; the values are compared where neither side is flagged."""
        it = self._item(name, "rel", tol)
        it["n"] += 1
        ref_flag = ref_flag or ""
        if mflag or ref_flag:
            if mflag != ref_flag:
                it["bad"] += 1
                it["dev"] = np.inf
                it["where"] = f"{where} flag {mflag or '-'} vs {ref_flag or '-'}"
                it["info"] = ""
            return
        d = float(reldev(mine, ref_val))
        if d > tol:
            it["bad"] += 1
        if d > it["dev"] or (d > tol and not it["where"]):
            it["dev"] = d
            it["where"] = where
            it["info"] = f"{mine:.10g} vs {ref_val:.10g}"

    def absrel(self, name, mine, ref, abs_tol, rel_tol, where=""):
        """Within abs_tol absolute or rel_tol relative; the score is the smaller tolerance share."""
        it = self._item(name, "absrel", (abs_tol, rel_tol))
        it["n"] += 1
        d_abs = abs(mine - ref) if (np.isfinite(mine) and np.isfinite(ref)) else np.inf
        d_rel = float(reldev(mine, ref))
        score = min(d_abs / abs_tol, d_rel / rel_tol)
        if score > 1.0:
            it["bad"] += 1
        if score > it["dev"] or (score > 1.0 and not it["where"]):
            it["dev"] = score
            it["where"] = where
            it["info"] = f"{mine:.4g} vs {ref:.4g}, |diff| {d_abs:.2g}, rel {d_rel:.2g}"

    def flag(self, name, ok, where=""):
        it = self._item(name, "flag")
        it["n"] += 1
        if not ok:
            it["bad"] += 1
            if not it["where"]:
                it["where"] = where

    def note(self, name, text):
        it = self._item(name, "note")
        it["info"] = text

    def lines(self):
        ok_all = True
        out = []
        width = max(len(k) for k in self.items) if self.items else 40
        for name, it in self.items.items():
            if it["kind"] == "note":
                out.append(f"{name:<{width}}  {it['info']}")
                continue
            ok = it["bad"] == 0 and it["n"] > 0
            ok_all &= ok
            if it["kind"] == "rel":
                val = f"max dev {it['dev']:.1e} (tol {it['tol']:.0e}, n={it['n']})"
            elif it["kind"] == "abs":
                val = f"max |diff| {it['dev']:.1e} (tol {it['tol']:g}, n={it['n']}; {it['info']})"
            elif it["kind"] == "absrel":
                val = f"worst {it['dev']:.2f} of tol (n={it['n']}; {it['info']})"
            else:
                val = f"{it['bad']} of {it['n']} fail"
            tail = f"  [worst at {it['where']}]" if (it["kind"] in ("absrel", "abs") and it["where"]) else ""
            if not ok:
                tail = f"  [worst at {it['where']}" + (f": {it['info']}" if it["info"] and it["kind"] == "rel"
                                                        else "") + "]"
                if it["n"] == 0:
                    tail = "  [nothing compared]"
            out.append(f"{name:<{width}}  {val:<64} {'ok' if ok else 'MISMATCH'}{tail}")
        return out, ok_all


# ----------------------------------------------------------------------------------------
# CSV access
# ----------------------------------------------------------------------------------------
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fnum(s):
    if s is None or s == "":
        return math.nan
    return float(s)


def tkey(t):
    return f"{float(t):.6g}"


def akey(a):
    return f"{float(a):g}"


def relpath(p):
    return os.path.relpath(Path(p).resolve(), REPO)


# ----------------------------------------------------------------------------------------
# arrays (protocol "Arrays"): the weights of the first evaluation arrays of E9
# ----------------------------------------------------------------------------------------
def e9_weights(cfg, n):
    out = np.empty((n, cfg["R"], cfg["C"]))
    for a in range(n):
        ss = np.random.SeedSequence([cfg["e9_seed_base"], cfg["e9_branch_eval"], 16, 1, a])
        rng = np.random.default_rng(ss.spawn(4)[0])
        out[a] = np.clip(rng.normal(0.0, cfg["w_sigma"], (cfg["R"], cfg["C"])), -1.0, 1.0)
    return out


# ----------------------------------------------------------------------------------------
# device moments and pair tables (protocol "Row statistics given the weights")
# ----------------------------------------------------------------------------------------
class CaseModel:
    """Device moments of one case on the 2001 targets of |v| in [0, 1]."""

    def __init__(self, idx, entry, cfg):
        name, stats, mod, g_min = entry
        self.idx, self.name = idx, name
        self.measured = stats == "measured"
        n_v = int(cfg["n_v"])
        self.v_tab = np.linspace(0.0, 1.0, (n_v + 1) // 2)
        self.v_grid = np.linspace(-1.0, 1.0, n_v)
        self.pidx = np.abs(np.arange(n_v) - (n_v - 1) // 2)
        self._D, self._P = {}, {}
        if self.measured:
            self.dev = MODELS[mod]
            self.g_min = float(g_min)
            self.s = 1.0 - self.g_min
            self.t0_s = self.dev.t0_s
            k = int(math.ceil(math.log10(cfg["horizon_s"] / self.t0_s) - 1e-12))
            self.t_grid = [10.0 ** i for i in range(k + 1)]
            self.reads = ("one_read", "no_read")
            g = self.g_min + self.s * self.v_tab
            z = np.linspace(-cfg["z_max"], cfg["z_max"], int(cfg["n_z"]))
            wz = np.exp(-0.5 * z * z)
            self.wz = wz / wz.sum()
            gp = np.maximum(g[:, None] + self.dev.sigma_prog(g)[:, None] * z[None, :], 0.0)
            q = self.dev.q_read(gp)
            self.E1 = gp @ self.wz
            self.E2 = (gp * gp) @ self.wz
            self.E2q = (gp * gp * q * q) @ self.wz
            mu, sd = self.dev.nu_params(g)
            self.nu = np.abs(mu[:, None] + sd[:, None] * z[None, :])
        else:
            self.p = physics_params(E1Config())
            self.sigma_nu = float(mod)
            self.g_min = float(self.p.g_min)
            self.s = float(self.p.g_max - self.p.g_min)
            self.t0_s = None
            self.t_grid = [float(t) for t in cfg["prov_t_rel"]]
            self.reads = ("one_read",)
        self.g_tab = self.g_min + self.s * self.v_tab

    # -- one device ---------------------------------------------------------------------
    def F(self, t):
        return float(self.dev.read_factor(t)) if self.measured else 0.0

    def D(self, L):
        """E[exp(-nu L)] per target (measured)."""
        if L <= 0.0:
            return np.ones(self.v_tab.size)
        key = round(L, 12)
        if key not in self._D:
            self._D[key] = np.exp(-self.nu * L) @ self.wz
        return self._D[key]

    def _prov(self, L):
        key = round(L, 12)
        if key not in self._P:
            m1, m2 = np.empty(self.g_tab.size), np.empty(self.g_tab.size)
            for s in range(0, self.g_tab.size, 250):
                a, b = model.cell_moments(self.g_tab[s:s + 250], L, self.sigma_nu, self.p)
                m1[s:s + 250], m2[s:s + 250] = a, b
            self._P[key] = (m1, m2)
        return self._P[key]

    def m1(self, t):
        L = math.log(t)
        if self.measured:
            return self.E1 * self.D(L)
        return self._prov(L)[0]

    def var(self, t, read):
        L = math.log(t)
        if self.measured:
            m1 = self.E1 * self.D(L)
            F2 = self.F(t) ** 2 if read == "one_read" else 0.0
            return (self.E2 + F2 * self.E2q) * self.D(2.0 * L) - m1 * m1
        m1, m2 = self._prov(L)
        return m2 - m1 * m1

    def cov(self, t, t1, rho):
        """Device covariance of the conductances at t1 and t (protocol "Covariance")."""
        L, L1 = math.log(t), math.log(t1)
        if self.measured:
            m1 = self.E1 * self.D(L)
            m1b = self.E1 * self.D(L1)
            return (self.E2 + rho * self.F(t) * self.F(t1) * self.E2q) * self.D(L + L1) - m1 * m1b
        if rho != 0.0:
            raise ValueError("the provisional model has no read noise (rho = 0 only)")
        m1 = self._prov(L)[0]
        m1b = self._prov(L1)[0]
        # E[g0^2 e^{-nu (L + L1)}] is the second moment of cell_moments at (L + L1) / 2
        m2mid = self._prov(0.5 * (L + L1))[1]
        return m2mid - m1 * m1b

    # -- pair tables on v in [-1, 1] -----------------------------------------------------
    def pair(self, dev_tab):
        """Ve(v) (or the pair covariance) on the 4001 values of v: active plus inactive device."""
        return dev_tab[self.pidx] + dev_tab[0]


def faults_of(design):
    return ("data",) if design[4] else ("data", "checksum")


def shift_factor(design, fault):
    """a = factor * delta: data device c/m, checksum device 1/k."""
    _, m, c, k, _ = design
    return (c / m) if fault == "data" else (1.0 / k)


def row_var(W, design, tab, v_grid):
    """sigma_i^2 (or Cov_i) of every row and group, shape (A, R, K)."""
    _, m, c, k, digital = design
    A, R, C = W.shape
    K = C // m
    lam = c / m
    s2 = lam * lam * np.interp(W, v_grid, tab).reshape(A, R, K, m).sum(axis=3)
    if not digital:
        U = np.clip(lam * W.reshape(A, R, K, m).sum(axis=3), -1.0, 1.0)
        s2 = s2 + np.interp(U, v_grid, tab) / k
    return s2


# ----------------------------------------------------------------------------------------
# Gaussian values (protocol "Gaussian approximation", "Finite observation", "d_min")
# ----------------------------------------------------------------------------------------
def p_two_sided(mu, z):
    """P(|N(mu, 1)| > z)."""
    return ndtr(mu - z) + ndtr(-mu - z)


def mean_power_fn(scale, z):
    """a -> mean of P(|N(a * scale_i, 1)| > z) over the entries of scale."""
    scale = np.asarray(scale, dtype=float).ravel()
    return lambda a: float(np.mean(p_two_sided(a * scale, z)))


def dmin_faults(pa, facs, target):
    """d_min (bisection range delta in [1e-5, 1e4]) of every fault from one power function of the
    shift a = fac * delta; the faults differ only by the factor, so one root in a serves all."""
    out, root = {}, None
    for fac in facs:
        if pa(BISECT_LO * fac) >= target:
            out[fac] = (math.nan, "floor")
        elif pa(BISECT_HI * fac) < target:
            out[fac] = (math.nan, "inf")
        else:
            if root is None:
                root = brentq(lambda x: pa(math.exp(x)) - target, math.log(BISECT_LO * min(facs)),
                              math.log(BISECT_HI * max(facs)), xtol=1e-13, rtol=4.0 * np.finfo(float).eps,
                              maxiter=500)
            out[fac] = (math.exp(root) / fac, "")
    return out


def dmin_interp(deltas, p, target):
    """d_min on a shift grid: Phi^-1(p) linear in log delta; floor / inf at the ends."""
    p = np.asarray(p, dtype=float)
    hit = np.nonzero(p >= target)[0]
    if hit.size == 0:
        return math.nan, "inf"
    j = int(hit[0])
    if j == 0:
        return math.nan, "floor"
    z = ndtri(np.clip(p[j - 1:j + 1], 1e-15, 1.0 - 1e-15))
    x0, x1 = math.log(deltas[j - 1]), math.log(deltas[j])
    return math.exp(x0 + (ndtri(target) - z[0]) * (x1 - x0) / (z[1] - z[0])), ""


def obs_leverages(cfg, ci, design, sig_obs):
    """g_i of every row, input matrix and array for every N* (protocol "Finite observation").

    Inputs: one generator per case and design; for each array in order one draw of
    n_x x 128 x R values. g_i = x_i^T (X Sigma X^T)^-1 x_i equals the leverage of row i of
    Sigma^(1/2) X^T divided by sigma_i^2; with the QR decomposition of Sigma^(1/2) X^T (columns =
    inferences in order) the leverage for the first N* inferences is the sum of the squares of
    the first N* columns of Q.
    """
    _, m, c, k, digital = design
    n_obs = [int(n) for n in cfg["n_obs"]]
    n_max = max(n_obs)
    A, R = sig_obs.shape
    rng = np.random.default_rng(np.random.SeedSequence(
        [cfg["seed_base"], cfg["branch_obs"], ci, m, c, k, int(bool(digital))]))
    out = {n: np.empty((A, cfg["n_x"], R)) for n in n_obs}
    for a in range(A):
        X = rng.random((cfg["n_x"], n_max, R))
        Bt = sig_obs[a][None, :, None] * np.transpose(X, (0, 2, 1))       # (n_x, R, n_max)
        Q = np.linalg.qr(Bt)[0]                                            # (n_x, R, min(R, n_max))
        h = np.cumsum(Q * Q, axis=2)
        for n in n_obs:
            out[n][a] = h[:, :, n - 1] / (sig_obs[a] ** 2)[None, :]
    return out


def stuck_columns(cfg, ci, t, m, n_arrays, R):
    """One integers(0, m, R) call per array (protocol "Stuck-at faults")."""
    rng = np.random.default_rng(np.random.SeedSequence(
        [cfg["seed_base"], cfg["branch_stuck"], ci, int(round(math.log10(t)))]))
    return np.concatenate([rng.integers(0, m, R) for _ in range(n_arrays)])


def stuck_shifts(case, Wg, U, cols, m1_tab, lam, k=1):
    """Shift coef (s - E[G]) of every row for the four devices and both stuck values,
    and the targets |v| of the stuck devices and of their partners."""
    n = U.size
    w = Wg[np.arange(n), cols]
    v = {"checksum_pos": np.maximum(U, 0.0), "checksum_neg": np.maximum(-U, 0.0),
         "data_pos": np.maximum(w, 0.0), "data_neg": np.maximum(-w, 0.0)}
    coef = {"checksum_pos": 1.0 / k, "checksum_neg": -1.0 / k, "data_pos": -lam, "data_neg": lam}
    out = {}
    for dvc in STUCK_DEVICES:
        eg = np.interp(v[dvc], case.v_tab, m1_tab)
        for sname, sval in (("g_min", case.g_min), ("g_max", 1.0)):
            out[(dvc, sname)] = coef[dvc] * (sval - eg)
    return out, v


# ----------------------------------------------------------------------------------------
# the row law, rebuilt (protocol "Row law from sampled devices", "Bound for a soft fault",
# "Stuck-at faults")
# ----------------------------------------------------------------------------------------
def np_power(f, g, alphas):
    """Most powerful level-alpha test of the pmf f against the pmf g on the same bins
    (likelihood ratio, boundary randomized so that the size is exactly alpha)."""
    f = np.maximum(f, 0.0)
    g = np.maximum(g, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where(f > 0.0, g / f, np.where(g > 0.0, np.inf, -1.0))
    o = np.argsort(-lr, kind="stable")
    fs, gs = f[o], g[o]
    fc, gc = np.cumsum(fs), np.cumsum(gs)
    al = np.atleast_1d(np.asarray(alphas, dtype=float))
    j = np.searchsorted(fc, al, side="left")
    out = np.empty(al.size)
    for q in range(al.size):
        jj = int(j[q])
        if jj >= fs.size:
            out[q] = gc[-1]
            continue
        f0 = fc[jj - 1] if jj else 0.0
        g0 = gc[jj - 1] if jj else 0.0
        out[q] = g0 + (al[q] - f0) / fs[jj] * gs[jj]
    return np.minimum(out, 1.0)


class Grid:
    """Uniform grid x_k = k dx in FFT order (bin centres; k = 0, 1, ..., N/2 - 1, -N/2, ..., -1)."""

    def __init__(self, dx, half):
        N = 256
        while N * dx < 2.0 * half:
            N *= 2
        self.N, self.dx = N, dx
        k = np.arange(N)
        k[k >= N // 2] -= N
        self.x = k * dx
        self.omega = 2.0 * np.pi * np.fft.rfftfreq(N, dx)

    def phi(self, X):
        """DFT of the histogram (pmf) of the values X; values off the grid are dropped."""
        idx = np.rint(X / self.dx).astype(np.int64)
        idx = idx[np.abs(idx) < self.N // 2]
        pmf = np.bincount(idx % self.N, minlength=self.N) / X.size
        return np.fft.rfft(pmf)

    def window(self, half):
        nw = min(int(math.floor(half / self.dx + 1e-9)), self.N // 2 - 1)
        return np.r_[0:nw + 1, self.N - nw:self.N]


def sample_device(case, g, t, read, normals):
    """Conductance of the devices programmed to the target g at t/t0 = t, from the normals
    (programming, drift, read) of one set (protocol "Device law")."""
    xi, zeta, eta = normals
    if case.measured:
        gp = case.dev.program(g, xi)
        nu = case.dev.drift_nu(g, zeta)
        G = case.dev.drifted(gp, nu, t)
        if read == "one_read":
            G = case.dev.read(gp, G, t, eta)
        return G
    p = case.p
    g0 = np.maximum(g * (1.0 + p.sigma_p * xi), p.g0_floor)
    nu = np.clip(drift_model.mu_nu(g0, g_min=p.g_min, g_max=p.g_max, nu_hi=p.nu_hi, nu_lo=p.nu_lo)
                 + case.sigma_nu * zeta, p.nu_clip[0], p.nu_clip[1])
    return g0 * t ** (-nu) if t > 1.0 else g0


class Table:
    """FFTs of binned densities at the n_abs values of |v|; mixture of neighbours in between."""

    def __init__(self, n_abs, M):
        self.n_abs = n_abs
        self.step = 1.0 / (n_abs - 1)
        self.phi = np.empty((n_abs, M), dtype=np.complex128)

    def at(self, v):
        """Density of the stored |v| (scalar or vector of values), rows of FFTs."""
        u = np.atleast_1d(np.asarray(v, dtype=float)) / self.step
        j = np.minimum(u.astype(np.int64), self.n_abs - 2)
        lam = (u - j)[:, None]
        return (1.0 - lam) * self.phi[j] + lam * self.phi[j + 1]

    def signed(self, v):
        """Pair density at the stored values v (reflected for v < 0)."""
        v = np.atleast_1d(np.asarray(v, dtype=float))
        ph = self.at(np.abs(v))
        neg = v < 0.0
        ph[neg] = np.conj(ph[neg])
        return ph


class LawRebuild:
    """The row law of group 0 of the first n_arrays_law arrays of one design, rebuilt."""

    def __init__(self, case, cfg, design, read, t, seed_tail, rows, m1_tab, Ve, n_dev, n_abs,
                 with_stuck=False, stuck_cols=None, full_only=False):
        self.case, self.cfg, self.design, self.read, self.t = case, cfg, design, read, t
        _, m, c, k, digital = design
        lam = c / m
        self.lam, self.k, self.digital = lam, k, digital
        U, Wg, sig = rows["U"], rows["Wg"], rows["sig"]
        n = U.size
        win_s, cap_s, st_r = float(cfg["window_sigma"]), float(cfg["cap_sigma"]), float(cfg["stuck_range"])
        self.s_med = float(np.median(sig))
        dx = self.s_med / OWN_DX_PER_SIGMA
        big = max(float(np.sqrt(Ve.max())), float(sig.max()))
        d_grid = np.asarray(cfg["d_grid"], dtype=float)
        self.nd = 0 if full_only else d_grid.size
        full = [lam] + ([] if (digital or full_only) else [1.0 / k])
        self.shifts = np.concatenate([[] if full_only else d_grid * self.s_med, full])
        a_soft = min(float(self.shifts.max()), cap_s * float(sig.max()))
        soft = Grid(dx, win_s * big + a_soft + OWN_MARGIN_SIGMA * big)
        stuck = Grid(dx, win_s * big + st_r + 1.0 + OWN_MARGIN_SIGMA * big) if with_stuck else None
        alphas = [float(a) for a in cfg["alphas"]]
        self.alphas = alphas
        self.ia = int(np.argmin(np.abs(np.asarray(alphas) - cfg["alpha"])))

        # paired device samples: G_a at the target of |v| from the first set, G_b at the target
        # of 0 from the second set, the same normals for every table value; centered by m1
        rng = np.random.default_rng(np.random.SeedSequence([cfg["seed_base"]] + list(seed_tail)))
        set_a = rng.standard_normal((3, n_dev))
        set_b = rng.standard_normal((3, n_dev))
        mean = lambda v: float(np.interp(v, case.v_tab, m1_tab))  # noqa: E731
        Gb = sample_device(case, case.g_min, t, read, set_b) - mean(0.0)
        del set_b
        ck_scale = None if digital else (1.0 if k == 1 else 1.0 / k)
        scales = sorted({lam} | ({ck_scale} if ck_scale is not None else set()))
        tab_s = {sc: Table(n_abs, soft.N // 2 + 1) for sc in scales}
        if stuck is not None:
            tab_k = {sc: Table(n_abs, stuck.N // 2 + 1) for sc in (1.0, lam)}
            dev_k = {sc: Table(n_abs, stuck.N // 2 + 1) for sc in (1.0, lam)}
        for j in range(n_abs):
            v = j / (n_abs - 1)
            Ga = sample_device(case, case.g_min + case.s * v, t, read, set_a) - mean(v)
            L = Ga - Gb
            for sc in scales:
                tab_s[sc].phi[j] = soft.phi(sc * L)
            if stuck is not None:
                for sc in (1.0, lam):
                    tab_k[sc].phi[j] = stuck.phi(sc * L)
                    dev_k[sc].phi[j] = stuck.phi(sc * Ga)
        del set_a, Gb

        def row_parts(tabs, i):
            """(checksum part or None, data factors (m, M)) of row i."""
            ck = None
            if not digital:
                ck = tabs[ck_scale].signed(U[i])[0]
                if k > 1:
                    ck = ck ** k
            # the data devices enter with -(c/m): the reflected pair at w_ij
            dat = np.conj(tabs[lam].signed(Wg[i]))
            return ck, dat

        # soft fault: every row and shift
        P = np.ones((n, self.shifts.size, len(alphas)))
        sd_rel = np.empty(n)
        for i in range(n):
            ck, dat = row_parts(tab_s, i)
            ph = np.prod(dat, axis=0)
            if ck is not None:
                ph = ph * ck
            f = np.fft.irfft(ph, soft.N)
            m_1 = float(np.sum(soft.x * f))
            sd_rel[i] = math.sqrt(max(float(np.sum(soft.x * soft.x * f)) - m_1 * m_1, 0.0)) / sig[i] - 1.0
            sel = np.nonzero(self.shifts <= cap_s * sig[i])[0]
            if sel.size == 0:
                continue
            Gm = np.fft.irfft(ph[None, :] * np.cos(np.outer(self.shifts[sel], soft.omega)), soft.N, axis=1)
            for q, js in enumerate(sel):
                win = soft.window(win_s * sig[i] + self.shifts[js])
                P[i, js] = np_power(f[win], Gm[q, win], alphas)
        self.P_rows = P
        self.P = P.mean(axis=0)                        # (n_shift, n_alpha)
        self.sd_rel = sd_rel
        R = int(cfg["R"])
        self.worst = P.reshape(n // R, R, self.shifts.size, len(alphas)).min(axis=1).mean(axis=0)

        # stuck-at faults (reference design): rows of the first n_arrays_stuck arrays
        self.stuck = {}
        if stuck is not None:
            n_st = stuck_cols.size
            sh, vdev = stuck_shifts(case, Wg[:n_st], U[:n_st], stuck_cols, m1_tab, lam, k)
            res = {key: np.empty(n_st) for key in sh}
            for i in range(n_st):
                ck, dat = row_parts(tab_k, i)
                jc = int(stuck_cols[i])
                others = np.prod(np.delete(dat, jc, axis=0), axis=0)
                d_all = others * dat[jc]
                f = np.fft.irfft(ck * d_all, stuck.N)
                win = stuck.window(win_s * sig[i] + st_r)
                fw = f[win]
                w = Wg[i, jc]
                rest = {
                    # the partner device of the pair, at the scale |coef|, with its own sign
                    "checksum_pos": np.conj(dev_k[1.0].at(max(-U[i], 0.0))[0]) * d_all,
                    "checksum_neg": dev_k[1.0].at(max(U[i], 0.0))[0] * d_all,
                    "data_pos": ck * others * dev_k[lam].at(max(-w, 0.0))[0],
                    "data_neg": ck * others * np.conj(dev_k[lam].at(max(w, 0.0))[0]),
                }
                for (dvc, sname), s_all in sh.items():
                    gpmf = np.fft.irfft(rest[dvc] * np.exp(-1j * stuck.omega * s_all[i]), stuck.N)
                    res[(dvc, sname)][i] = np_power(fw, gpmf[win], [cfg["alpha"]])[0]
            self.stuck = {key: float(v.mean()) for key, v in res.items()}

    def _index(self, fault):
        return self.nd + (0 if fault == "data" else 1)

    def dmin(self, fault, ia=None):
        """d_min of the bound: Phi^-1(p) linear in log delta on the shift grid."""
        ia = self.ia if ia is None else ia
        fac = self.lam if fault == "data" else 1.0 / self.k
        return dmin_interp(self.shifts[:self.nd] / fac, self.P[:self.nd, ia], float(self.cfg["target_power"]))

    def p_full(self, fault, ia=None):
        return float(self.P[self._index(fault), self.ia if ia is None else ia])

    def p_worst(self, fault):
        return float(self.worst[self._index(fault), self.ia])


# ----------------------------------------------------------------------------------------
# the run's tables, indexed
# ----------------------------------------------------------------------------------------
ROW_KEYS = {
    "known": lambda r: (r["case"], r["design"], r["read"], tkey(r["t_rel"]), r["fault"]),
    "dmin": lambda r: (r["case"], r["design"], r["read"], tkey(r["t_rel"]), r["fault"]),
    "alpha": lambda r: (r["case"], r["design"], r["read"], tkey(r["t_rel"]), r["fault"], akey(r["alpha"])),
    "obs": lambda r: (r["case"], r["design"], tkey(r["t_rel"]), r["fault"], str(int(r["n_obs"]))),
    "sigma_rows": lambda r: (r["case"], r["design"], tkey(r["t_rel"])),
    "stuck": lambda r: (r["case"], tkey(r["t_rel"]), r["device"], r["stuck_at"]),
    "reference": lambda r: (r["case"], tkey(r["t_rel"]), tkey(r["t1_rel"]), r["rho_kind"], r["fault"]),
    "design": lambda r: (r["design"], tkey(r["t_rel"]), r["fault"]),
    "check": lambda r: (r["case"], r["design"], r["read"], tkey(r["t_rel"])),
    "conv": lambda r: (r["case"], r["design"], tkey(r["t_rel"]), akey(r["alpha"])),
}


class Tables:
    """The CSV files of the run, indexed by their key columns."""

    def __init__(self, run):
        self.raw, self.missing = {}, []
        for name in ROW_KEYS:
            path = run / f"{name}.csv"
            if path.is_file():
                self.raw[name] = read_csv(path)
            else:
                self.raw[name] = []
                self.missing.append(path.name)
        # known.csv: the rows of one case, design, read, t and fault in the order of delta
        self.known = defaultdict(list)
        for r in self.raw["known"]:
            self.known[ROW_KEYS["known"](r)].append(r)
        for v in self.known.values():
            v.sort(key=lambda r: float(r["delta"]))
        ix = {name: {ROW_KEYS[name](r): r for r in rows} for name, rows in self.raw.items() if name != "known"}
        self.dmin, self.alpha, self.obs = ix["dmin"], ix["alpha"], ix["obs"]
        self.sigma, self.stuck, self.reference = ix["sigma_rows"], ix["stuck"], ix["reference"]
        self.design, self.check, self.conv = ix["design"], ix["check"], ix["conv"]
        self.counts = {name: Counter(ROW_KEYS[name](r) for r in rows) for name, rows in self.raw.items()}
        self.counts["known"] = Counter((k, i) for k, v in self.known.items() for i in range(len(v)))


def check_rowsets(chk, tabs, expected):
    for name in ROW_KEYS:
        got = tabs.counts[name]
        exp = Counter(expected.get(name, []))
        missing = exp - got
        extra = got - exp
        where = ""
        if missing:
            where = f"missing {sum(missing.values())}, e.g. {next(iter(missing))}"
        elif extra:
            where = f"extra or repeated {sum(extra.values())}, e.g. {next(iter(extra))}"
        chk.flag("csv: row set of every file (expected rows, no extras)", not missing and not extra,
                 f"{name}.csv {where}")


def check_partials(chk, run, tabs):
    """partial/<job>.json rows are the CSV rows (same values as text)."""
    part = defaultdict(list)
    files = sorted((run / "partial").glob("*.json"))
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        for k, rows in d.items():
            part[k].extend(rows)
    names = {"known": "known", "alpha": "alpha", "obs": "obs", "dmin": "dmin", "stuck": "stuck",
             "reference": "reference", "sigma": "sigma_rows", "check": "check", "conv": "conv"}

    def txt(v):
        if isinstance(v, bool):
            return str(int(v))
        return "" if v is None else str(v)

    for k, csv_name in names.items():
        rows = tabs.raw[csv_name]
        header = list(rows[0].keys()) if rows else []
        # a column a job does not fill (the finite observation without read noise) is absent
        # from its partial rows and empty in the CSV
        a = Counter(tuple((kk, txt(r.get(kk))) for kk in header) for r in part.get(k, [])
                    if set(r) <= set(header))
        a["__unknown_columns__"] = sum(1 for r in part.get(k, []) if not set(r) <= set(header))
        a = +a
        b = Counter(tuple(r.items()) for r in rows)
        chk.flag("partial/<job>.json: rows equal to the CSV rows", a == b and len(files) > 0,
                 f"{csv_name}.csv: {sum((b - a).values())} CSV rows not in partial/, "
                 f"{sum((a - b).values())} partial rows not in the CSV")


# ----------------------------------------------------------------------------------------
# main parts
# ----------------------------------------------------------------------------------------
def check_plan(chk, cj, cfg, plan, smoke):
    norm = lambda x: json.loads(json.dumps(x))  # noqa: E731
    chk.flag("plan: cases and designs of config.json equal E10_config",
             norm(plan.get("cases")) == norm([list(c) for c in MODEL_CASES])
             and norm(plan.get("designs")) == norm([list(d) for d in DESIGNS]),
             "cases or designs differ")
    chk.flag("plan: config of config.json equals its plan", norm(cj.get("config")) == norm(plan.get("e10")),
             "config and plan.e10 differ")
    bad = [k for k, v in PROTOCOL_CONST.items() if norm(cfg.get(k)) != norm(v)]
    dg = np.asarray(cfg["d_grid"], dtype=float)
    ratios = dg[1:] / dg[:-1]
    if not (abs(dg[0] - 0.05) < 1e-12 and abs(dg[-1] - 25.0) < 1e-9 and np.allclose(ratios, ratios[0], rtol=1e-9)):
        bad.append("d_grid")
    full = norm(dataclasses.asdict(E10Config()))
    for key in ("check_jobs", "conv_points"):
        if norm(cfg.get(key)) != full[key]:
            bad.append(key)
    chk.flag("plan: protocol constants (seeds, alpha grid, N*, quadrature, grid rules, shifts, G1, G2)",
             not bad, ", ".join(bad))
    diff = [k for k in full if norm(cfg.get(k)) != full[k]]
    if smoke:
        chk.note("plan: smoke run, reduced sizes", ", ".join(f"{k} {json.dumps(cfg.get(k))}" for k in diff
                                                            if k != "d_grid") +
                 (f", d_grid {len(cfg['d_grid'])} shifts" if "d_grid" in diff else ""))
    else:
        chk.flag("plan: sizes of a full run equal E10_config", not diff, ", ".join(diff))


def same_ts(ts, s):
    return str(ts) == s or (ts != "" and fnum(s) == ts)


def gaussian_part(chk, cfg, cases, designs, W, tabs, say):
    """Part 2: every Gaussian value of every case and design, recomputed."""
    R = int(cfg["R"])
    alpha = float(cfg["alpha"])
    z2 = float(ndtri(1.0 - alpha / 2.0))
    z1 = float(ndtri(1.0 - alpha))
    target = float(cfg["target_power"])
    n_g, n_l, n_o, n_s = (int(cfg[k]) for k in ("n_arrays_gauss", "n_arrays_law", "n_arrays_obs",
                                                 "n_arrays_stuck"))
    d_grid = np.asarray(cfg["d_grid"], dtype=float)
    ref = designs[0]
    expected = defaultdict(list)
    for case in cases:
        job_designs = designs if case.name == "hermes1" else [ref]
        for ti, t in enumerate(case.t_grid):
            ts = "" if case.t0_s is None else case.t0_s * t
            m1_tab = case.m1(t)
            var_tab = {rd: case.var(t, rd) for rd in case.reads}
            Ve = {rd: case.pair(var_tab[rd]) for rd in case.reads}
            for design in job_designs:
                dname, m, c, k, digital = design
                reads = case.reads if design == ref else ("one_read",)
                for rd in reads:
                    s2 = row_var(W[:n_g], design, Ve[rd], case.v_grid)
                    sig_all = np.sqrt(s2)
                    sig_law = sig_all[:n_l, :, 0].ravel()
                    sig_obs = sig_all[:n_o, :, 0]
                    s_med = float(np.median(sig_law))
                    ve_w = np.interp(W[:n_g], case.v_grid, Ve[rd])
                    col_p50 = float(np.median(np.sqrt(ve_w.sum(axis=1))))       # columns of (A, C)
                    pair_p50 = float(np.median(np.sqrt(ve_w)))
                    w = f"{case.name} {dname} {rd} t/t0={t:g}"
                    if rd == "one_read":
                        expected["sigma_rows"].append((case.name, dname, tkey(t)))
                        r = tabs.sigma.get((case.name, dname, tkey(t)))
                        if r is not None:
                            chk.rel("sigma_rows.csv: p10, p50, p90 of sigma_i (1e-6)",
                                    np.percentile(sig_all.ravel(), [10, 50, 90]),
                                    [fnum(r["sigma_p10"]), fnum(r["sigma_p50"]), fnum(r["sigma_p90"])],
                                    TOL_POW, w)
                            chk.rel("sigma_rows.csv, dmin.csv: median column error and pair spread (1e-6)",
                                    [col_p50, pair_p50], [fnum(r["col_sd_p50"]), fnum(r["pair_sd_p50"])],
                                    TOL_POW, w)
                            chk.flag("csv: t_s = t0 t/t0 (measured), empty (provisional)", same_ts(ts, r["t_s"]), w)
                        lev = obs_leverages(cfg, case.idx, design, sig_obs)
                    faults = faults_of(design)
                    facs = [shift_factor(design, f_) for f_ in faults]
                    # the shift grid a = d sigma_med is the same for both faults (delta differs)
                    a = d_grid * s_med
                    p_same = np.array([np.mean(p_two_sided(aj / sig_law, z2)) for aj in a])
                    p_all = np.array([np.mean(p_two_sided(aj / sig_all, z2)) for aj in a])
                    pa_all = mean_power_fn(1.0 / sig_all, z2)
                    dm_all = dmin_faults(pa_all, facs, target)
                    dm_same = dmin_faults(mean_power_fn(1.0 / sig_law, z2), facs, target)
                    dm_orows = dmin_faults(mean_power_fn(1.0 / sig_obs, z2), facs, target)
                    if rd == "one_read":
                        pa_obs = {int(n): mean_power_fn(np.sqrt(lev[int(n)]), z2) for n in cfg["n_obs"]}
                        dm_obs = {n: dmin_faults(pa_obs[n], facs, target) for n in pa_obs}
                    for fault, fac in zip(faults, facs):
                        wf = f"{w} {fault}"
                        key = (case.name, dname, rd, tkey(t), fault)
                        expected["dmin"].append(key)
                        for al in cfg["alphas"]:
                            expected["alpha"].append(key + (akey(al),))
                        expected["known"].extend((key, i) for i in range(d_grid.size))
                        # known.csv
                        kr = tabs.known.get(key, [])
                        if len(kr) == d_grid.size:
                            chk.rel("known.csv: delta of the shift grid (1e-6)", a / fac,
                                    [fnum(r["delta"]) for r in kr], TOL_POW, wf)
                            chk.rel("known.csv: Gaussian bound, same rows (1e-6)", p_same,
                                    [fnum(r["p_gauss_same_rows"]) for r in kr], TOL_POW, wf)
                            chk.rel("known.csv: Gaussian bound, all rows (1e-6)", p_all,
                                    [fnum(r["p_gauss"]) for r in kr], TOL_POW, wf)
                        # dmin.csv
                        r = tabs.dmin.get(key)
                        if r is not None:
                            chk.flag("csv: t_s = t0 t/t0 (measured), empty (provisional)", same_ts(ts, r["t_s"]), wf)
                            chk.rel("dmin.csv: p_gauss_at1, all rows (1e-6)", pa_all(fac), fnum(r["p_gauss_at1"]),
                                    TOL_POW, wf)
                            dv, df = dm_all[fac]
                            chk.dmin("dmin.csv: dmin_gauss, all rows (1e-4)", dv, df, fnum(r["dmin_gauss"]),
                                     r["dmin_gauss_flag"], TOL_DMIN, wf)
                            dv, df = dm_same[fac]
                            chk.dmin("dmin.csv: dmin_gauss_same_rows (1e-4)", dv, df, fnum(r["dmin_gauss_same_rows"]),
                                     r["dmin_gauss_same_rows_flag"], TOL_DMIN, wf)
                            dv, df = dmin_interp(a / fac, p_same, target)
                            chk.dmin("dmin.csv: dmin_gauss_same_rows_grid, interpolated on the shift grid (1e-6)",
                                     dv, df, fnum(r["dmin_gauss_same_rows_grid"]),
                                     r["dmin_gauss_same_rows_grid_flag"], TOL_POW, wf)
                            dv, df = dm_orows[fac]
                            chk.dmin("dmin.csv: dmin_gauss_obs_rows (1e-4)", dv, df, fnum(r["dmin_gauss_obs_rows"]),
                                     r["dmin_gauss_obs_rows_flag"], TOL_DMIN, wf)
                            chk.rel("sigma_rows.csv, dmin.csv: median column error and pair spread (1e-6)",
                                    [col_p50, pair_p50], [fnum(r["col_sd_p50"]), fnum(r["pair_sd_p50"])],
                                    TOL_POW, wf)
                        # finite observation
                        if rd == "one_read":
                            for n in pa_obs:
                                dv, df = dm_obs[n][fac]
                                ko = (case.name, dname, tkey(t), fault, str(n))
                                expected["obs"].append(ko)
                                ro = tabs.obs.get(ko)
                                if ro is not None:
                                    chk.rel("obs.csv: power at full scale (1e-6)", pa_obs[n](fac), fnum(ro["p_at1"]),
                                            TOL_POW, f"{wf} N*={n}")
                                    chk.dmin("obs.csv: d_min (1e-4)", dv, df, fnum(ro["dmin"]), ro["dmin_flag"],
                                             TOL_DMIN, f"{wf} N*={n}")
                                if r is not None:
                                    rv = fnum(r[f"dmin_obs_{n}"])
                                    chk.dmin("dmin.csv: finite-observation d_min (1e-4)", dv, df, rv,
                                             df if (df and not np.isfinite(rv)) else "", TOL_DMIN,
                                             f"{wf} N*={n}")
                        elif r is not None:
                            chk.flag("dmin.csv: finite-observation columns empty without read noise",
                                     all(r[f"dmin_obs_{int(n)}"] == "" for n in cfg["n_obs"]), wf)
            # reference and two read states (reference design, one read)
            s2_t = row_var(W[:n_g], ref, Ve["one_read"], case.v_grid)
            check_reference(chk, cfg, case, t, ts, W, s2_t, tabs, expected, z2, target)
            # stuck-at: shifts, one-sided Gaussian power, the near-alpha flag
            m, c = int(ref[1]), int(ref[2])
            lam = c / m
            Wg = W[:n_s, :, :m].reshape(n_s * R, m)
            U = np.clip(lam * Wg.sum(axis=1), -1.0, 1.0)
            sig_st = np.sqrt(s2_t[:n_s, :, 0].ravel())
            cols = stuck_columns(cfg, case.idx, t, m, n_s, R)
            sh, _ = stuck_shifts(case, Wg, U, cols, m1_tab, lam)
            for (dvc, sname), s in sh.items():
                ks = (case.name, tkey(t), dvc, sname)
                expected["stuck"].append(ks)
                r = tabs.stuck.get(ks)
                if r is None:
                    continue
                w = f"{case.name} t/t0={t:g} {dvc} {sname}"
                chk.rel("stuck.csv: mean absolute shift (1e-6)", np.mean(np.abs(s)), fnum(r["mean_abs_shift"]),
                        TOL_POW, w)
                chk.rel("stuck.csv: one-sided Gaussian power of the shift (1e-6)",
                        np.mean(ndtr(np.abs(s) / sig_st - z1)), fnum(r["p_gauss_shift_one_sided"]), TOL_POW, w)
                chk.flag("stuck.csv: near_alpha = 1 where p_law < 2 alpha", int(r["near_alpha"]) ==
                         int(fnum(r["p_law"]) < 2.0 * alpha), w)
                chk.flag("csv: t_s = t0 t/t0 (measured), empty (provisional)", same_ts(ts, r["t_s"]), w)
        say(f"# case {case.name}: Gaussian values recomputed")
    return expected


def check_reference(chk, cfg, case, t, ts, W, s2_t, tabs, expected, z2, target):
    """Pre-fault reference and two read states (protocol "Pre-fault reference and two read states")."""
    if t <= 1.0:
        return
    n_g = int(cfg["n_arrays_gauss"])
    ref = ("m16_c1", int(cfg["m"]), int(cfg["c"]), 1, False)
    t1s = [1.0]
    if abs(t / 10.0 - 1.0) > 1e-12:
        t1s.append(t / 10.0)
    kinds = ("0", "F", "1") if case.measured else ("0",)
    for t1 in t1s:
        s2_1 = row_var(W[:n_g], ref, case.pair(case.var(t1, "one_read")), case.v_grid)
        for kind in kinds:
            rho = {"0": 0.0, "1": 1.0}.get(kind)
            if kind == "F":
                rho = case.F(t1) / case.F(t)
            cv = row_var(W[:n_g], ref, case.pair(case.cov(t, t1, rho)), case.v_grid)
            cond = s2_t - cv * cv / s2_1
            q2 = (s2_1 + s2_t - 2.0 * cv) / (s2_1 * s2_t - cv * cv)
            ratio_p50 = float(np.median(np.sqrt(cond / s2_t)))
            pr = mean_power_fn(1.0 / np.sqrt(cond), z2)
            p2 = mean_power_fn(np.sqrt(q2), z2)
            facs = [shift_factor(ref, f_) for f_ in ("data", "checksum")]
            dm_r = dmin_faults(pr, facs, target)
            dm_2 = dmin_faults(p2, facs, target)
            for fault, fac in zip(("data", "checksum"), facs):
                key = (case.name, tkey(t), tkey(t1), kind, fault)
                expected["reference"].append(key)
                r = tabs.reference.get(key)
                if r is None:
                    continue
                w = f"{case.name} t/t0={t:g} t1/t0={t1:g} rho {kind} {fault}"
                chk.rel("reference.csv: rho (1e-6)", rho, fnum(r["rho"]), TOL_POW, w)
                chk.rel("reference.csv: median conditional spread ratio (1e-6)", ratio_p50,
                        fnum(r["sigma_ratio_p50"]), TOL_POW, w)
                chk.rel("reference.csv: reference power at full scale (1e-6)", pr(fac), fnum(r["p_reference_at1"]),
                        TOL_POW, w)
                chk.rel("reference.csv: two-read-state power at full scale (1e-6)", p2(fac),
                        fnum(r["p_two_reads_at1"]), TOL_POW, w)
                dv, df = dm_r[fac]
                chk.dmin("reference.csv: d_min with the reference (1e-4)", dv, df, fnum(r["dmin_reference"]),
                         r["dmin_reference_flag"], TOL_DMIN, w)
                dv, df = dm_2[fac]
                chk.dmin("reference.csv: d_min with two read states (1e-4)", dv, df, fnum(r["dmin_two_reads"]),
                         r["dmin_two_reads_flag"], TOL_DMIN, w)
                chk.flag("csv: t_s = t0 t/t0 (measured), empty (provisional)", same_ts(ts, r["t_s"]), w)


def pick_times(grid, wanted):
    if all(any(abs(g / w - 1.0) < 1e-9 for g in grid) for w in wanted):
        return [g for g in grid if any(abs(g / w - 1.0) < 1e-9 for w in wanted)]
    return sorted({grid[0], grid[len(grid) // 2], grid[-1]})


def law_rows(case, cfg, design, W, Ve):
    """Rows of group 0 of the first n_arrays_law arrays: U, weights, sigma_i."""
    _, m, c, k, digital = design
    n_l, R = int(cfg["n_arrays_law"]), int(cfg["R"])
    lam = c / m
    Wg = W[:n_l, :, :m].reshape(n_l * R, m)
    U = np.clip(lam * Wg.sum(axis=1), -1.0, 1.0)
    s2 = lam * lam * np.interp(Wg, case.v_grid, Ve).sum(axis=1)
    if not digital:
        s2 = s2 + np.interp(U, case.v_grid, Ve) / k
    return dict(U=U, Wg=Wg, sig=np.sqrt(s2))


def compare_law(chk, cfg, lr, case, design, rd, t, tabs, info):
    """The rebuilt bound against dmin.csv (and, for information, known.csv and alpha.csv)."""
    dname = design[0]
    for fault in faults_of(design):
        key = (case.name, dname, rd, tkey(t), fault)
        w = f"{case.name} {dname} {rd} t/t0={t:g} {fault}"
        r = tabs.dmin.get(key)
        if r is None:
            chk.flag("row law: rows of the rebuilt jobs present in dmin.csv", False, w)
            continue
        chk.absrel("row law: bound at full scale, dmin.csv p_law_at1 (0.01 abs or 5 % rel)",
                   lr.p_full(fault), fnum(r["p_law_at1"]), LAW_ABS, LAW_REL, w)
        chk.absrel("row law: worst-position bound at full scale, dmin.csv p_law_worst_at1 (0.01 abs or 5 % rel)",
                   lr.p_worst(fault), fnum(r["p_law_worst_at1"]), LAW_ABS, LAW_REL, w)
        dv, df = lr.dmin(fault)
        chk.dmin("row law: d_min of the bound, dmin.csv dmin_law (5 % rel)", dv, df,
                 fnum(r["dmin_law"]), r["dmin_law_flag"], LAW_DMIN_REL, w)
        chk.absdiff("row law: spread of the law against sigma_i, dmin.csv law_sd_dev_max (0.01 abs)",
                    float(np.max(np.abs(lr.sd_rel))), fnum(r["law_sd_dev_max"]), LAW_SD_ABS, w)
        chk.absdiff("row law: spread of the law against sigma_i, dmin.csv law_sd_dev_mean (0.01 abs)",
                    float(np.mean(lr.sd_rel)), fnum(r["law_sd_dev_mean"]), LAW_SD_ABS, w)
        kr = tabs.known.get(key, [])
        if len(kr) == lr.nd:
            info["known"].append(float(np.max(np.abs(lr.P[:lr.nd, lr.ia] - np.array([fnum(x["p_law"]) for x in kr])))))
        for ia, al in enumerate(cfg["alphas"]):
            ra = tabs.alpha.get(key + (akey(al),))
            if ra is None:
                continue
            dva, dfa = lr.dmin(fault, ia)
            dd = float(reldev(dva, fnum(ra["dmin_law"]))) if not (dfa or ra["dmin_law_flag"]) else \
                (0.0 if dfa == ra["dmin_law_flag"] else np.inf)
            info["alpha"].append((abs(lr.p_full(fault, ia) - fnum(ra["p_law_at1"])), dd, al))


def law_part(chk, cfg, cases, designs, W, tabs, n_dev, say):
    """Part 3: the row law rebuilt with own device seeds, grid and convolutions."""
    R = int(cfg["R"])
    n_s = int(cfg["n_arrays_stuck"])
    n_abs = (int(cfg["n_v_table"]) + 1) // 2
    ref = designs[0]
    byname = {cs.name: cs for cs in cases}
    bydesign = {d[0]: d for d in designs}
    info = {"known": [], "alpha": []}
    for name, reads, wanted in REBUILD:
        case = byname.get(name)
        if case is None:
            chk.flag("row law: rebuilt cases present in the run", False, name)
            continue
        times = pick_times(case.t_grid, wanted)
        for t in times:
            ti = case.t_grid.index(t)
            m1_tab = case.m1(t)
            for rd in reads:
                Ve = case.pair(case.var(t, rd))
                rows = law_rows(case, cfg, ref, W, Ve)
                with_stuck = rd == "one_read"
                cols = stuck_columns(cfg, case.idx, t, int(ref[1]), n_s, R) if with_stuck else None
                read_index = 0 if rd == "one_read" else 1
                lr = LawRebuild(case, cfg, ref, rd, t, [BRANCH_OWN, case.idx, read_index, ti], rows, m1_tab, Ve,
                                n_dev, n_abs, with_stuck, cols)
                compare_law(chk, cfg, lr, case, ref, rd, t, tabs, info)
                if with_stuck:
                    for (dvc, sname), pv in lr.stuck.items():
                        r = tabs.stuck.get((case.name, tkey(t), dvc, sname))
                        w = f"{case.name} t/t0={t:g} {dvc} {sname}"
                        if r is None:
                            chk.flag("row law: rows of the rebuilt jobs present in stuck.csv", False, w)
                            continue
                        chk.absrel("row law: stuck-at bound, stuck.csv p_law (0.01 abs or 5 % rel)", pv,
                                   fnum(r["p_law"]), LAW_ABS, LAW_REL, w)
                say(f"# row law rebuilt: {case.name} {ref[0]} {rd} t/t0={t:g}")
                if case.name == "hermes1" and rd == "one_read" and t == times[-1]:
                    e2 = LawRebuild(case, cfg, ref, rd, t, [BRANCH_OWN_REPLICATE, case.idx, read_index, ti], rows,
                                    m1_tab, Ve, n_dev, n_abs, True, cols)
                    dp = float(np.max(np.abs(e2.P[:, lr.ia] - lr.P[:, lr.ia])))
                    ds = max(abs(e2.stuck[k_] - lr.stuck[k_]) for k_ in lr.stuck)
                    dd = max(float(reldev(e2.dmin(f_)[0], lr.dmin(f_)[0])) for f_ in ("data", "checksum"))
                    chk.note(f"(info) row law: two device seeds of the rebuild, hermes1 one read t/t0={t:g}",
                             f"max |diff| of the bound {dp:.1e}, of the stuck-at bound {ds:.1e}; d_min rel {dd:.1e}")
                    # design measures: they use the table seeds of hermes1 (here the own seeds)
                    for dname in REBUILD_DESIGNS:
                        design = bydesign.get(dname)
                        if design is None:
                            continue
                        rows_d = law_rows(case, cfg, design, W, Ve)
                        ld = LawRebuild(case, cfg, design, rd, t, [BRANCH_OWN, case.idx, read_index, ti], rows_d,
                                        m1_tab, Ve, n_dev, n_abs)
                        compare_law(chk, cfg, ld, case, design, rd, t, tabs, info)
                        say(f"# row law rebuilt: {case.name} {dname} {rd} t/t0={t:g}")
    if info["known"]:
        chk.note("(info) row law: bound on the shift grid, known.csv p_law", f"max |diff| {max(info['known']):.3g}")
    if info["alpha"]:
        worst_p = max(info["alpha"], key=lambda x: x[0])
        worst_d = max(info["alpha"], key=lambda x: x[1])
        chk.note("(info) row law: alpha grid, alpha.csv", f"max |diff| of the bound at full scale "
                 f"{worst_p[0]:.3g} (alpha {worst_p[2]:g}); max rel diff of d_min {worst_d[1]:.3g} "
                 f"(alpha {worst_d[2]:g})")

    # two points of the spacing check, rebuilt with 161 and 321 values of |v|
    for pi in REBUILD_CONV:
        if pi >= len(cfg["conv_points"]):
            continue
        cname, dname, t = cfg["conv_points"][pi]
        case, design = byname.get(cname), bydesign.get(dname)
        if case is None or design is None:
            continue
        t = float(t)
        m1_tab = case.m1(t)
        Ve = case.pair(case.var(t, "one_read"))
        rows = law_rows(case, cfg, design, W, Ve)
        seed = [BRANCH_OWN, case.idx, 300 + pi]
        lt = LawRebuild(case, cfg, design, "one_read", t, seed, rows, m1_tab, Ve, n_dev, n_abs, full_only=True)
        lh = LawRebuild(case, cfg, design, "one_read", t, seed, rows, m1_tab, Ve, n_dev, 2 * n_abs - 1,
                        full_only=True)
        changes = []
        for ia, al in enumerate(cfg["alphas"]):
            r = tabs.conv.get((cname, dname, tkey(t), akey(al)))
            w = f"{cname} {dname} t/t0={t:g} alpha {al:g}"
            if r is None:
                chk.flag("row law: rows of the rebuilt points present in conv.csv", False, w)
                continue
            pt, ph = lt.p_full("data", ia), lh.p_full("data", ia)
            changes.append(ph / pt - 1.0)
            chk.absrel("row law: spacing check, conv.csv p_law_table (0.01 abs or 5 % rel)", pt,
                       fnum(r["p_law_table"]), LAW_ABS, LAW_REL, w)
            chk.absrel("row law: spacing check, conv.csv p_law_half_spacing (0.01 abs or 5 % rel)", ph,
                       fnum(r["p_law_half_spacing"]), LAW_ABS, LAW_REL, w)
        if changes:
            chk.note(f"(info) row law: own spacing change, {cname} {dname} t/t0={t:g}",
                     "p(321) / p(161) - 1 = " + "/".join(f"{x:+.4f}" for x in changes) + " (alpha "
                     + "/".join(f"{a:g}" for a in cfg["alphas"]) + ")")
        say(f"# row law rebuilt: spacing point {pi} ({cname} {dname} t/t0={t:g})")


def design_part(chk, cfg, cases, designs, tabs, expected):
    """Part 4a: overhead columns of design.csv; its copies of dmin.csv."""
    R, C = int(cfg["R"]), int(cfg["C"])
    main = next(cs for cs in cases if cs.name == "hermes1")
    for design in designs:
        dname, m, c, k, digital = design
        over = dict(extra_analog_cells_per_data_column=0.0 if digital else k / m,
                    digital_macs_per_array_and_inference=R * C / m if digital else 0.0,
                    digital_macs_share_of_mvm=1.0 / m if digital else 0.0,
                    digital_checksum_words_per_array=R * C / m if digital else 0.0,
                    adc_conversions_per_group=0.0 if digital else float(k))
        for t in main.t_grid:
            for fault in faults_of(design):
                key = (dname, tkey(t), fault)
                expected["design"].append(key)
                r = tabs.design.get(key)
                if r is None:
                    continue
                w = f"{dname} t/t0={t:g} {fault}"
                chk.flag("design.csv: m, c, k, digital_checksum of the design",
                         (int(r["m"]), int(r["c"]), int(r["k"]), int(r["digital_checksum"])) ==
                         (m, c, k, int(bool(digital))), w)
                chk.rel("design.csv: overhead columns from the protocol's formulas", list(over.values()),
                        [fnum(r[kk]) for kk in over], 1e-12, w)
                chk.flag("csv: t_s = t0 t/t0 (measured), empty (provisional)", fnum(r["t_s"]) == main.t0_s * t, w)
                d = tabs.dmin.get(("hermes1", dname, "one_read", tkey(t), fault))
                if d is not None:
                    cols = ("dmin_law", "dmin_law_flag", "dmin_gauss", "p_law_at1", "p_law_worst_at1", "p_gauss_at1",
                            "dmin_obs_1", "dmin_obs_20", "dmin_obs_128")
                    chk.flag("design.csv: d_min and powers equal to dmin.csv", all(r[cc] == d[cc] for cc in cols), w)
    # alpha.csv at the main alpha against dmin.csv
    for key, d in tabs.dmin.items():
        ra = tabs.alpha.get(key + (akey(cfg["alpha"]),))
        if ra is None:
            continue
        chk.flag("alpha.csv at alpha = 1 %: equal to dmin.csv",
                 (ra["p_law_at1"], ra["dmin_law"], ra["dmin_law_flag"]) ==
                 (d["p_law_at1"], d["dmin_law"], d["dmin_law_flag"]), str(key))


def check_criterion_part(chk, cfg, cases, designs, tabs, expected):
    """Part 4b: within_tolerance of every check.csv row, recomputed from its own columns."""
    n_exp = int(cfg["check_arrays"]) * int(cfg["R"]) * int(cfg["check_reps"])
    z, zs, rt = float(cfg["check_z"]), float(cfg["check_z_strata"]), float(cfg["check_rel_tol"])
    n_strata = len(cfg["check_strata"]) + 1
    ref = designs[0][0]
    byname = {cs.name: cs for cs in cases}
    for cname, dname, rd in cfg["check_jobs"]:
        for t in byname[cname].t_grid:
            expected["check"].append((cname, dname, rd, tkey(t)))

    def within(e, p, n, zz, floor):
        if not (n > 0 and np.isfinite(e)):
            return False
        return abs(e - p) <= max(zz * math.sqrt(p * (1.0 - p) / n), floor)

    for r in tabs.raw["check"]:
        w = f"{r['case']} {r['design']} {r['read']} t/t0={float(r['t_rel']):g}"
        n = int(r["n_values"])
        chk.flag("check.csv: n_values = check_arrays x R x check_reps", n == n_exp, w)
        noms = [fnum(r[cc]) for cc in ("tail_lo_nominal", "tail_hi_nominal", "tail_lo2_nominal", "tail_hi2_nominal")]
        chk.rel("check.csv: nominal tail shares (0.5 %, 0.05 %)", noms, list(QUANTILES), 1e-9, w)
        ok = True
        for s in ("tail_lo", "tail_hi", "tail_lo2", "tail_hi2"):
            p = fnum(r[f"{s}_nominal"])
            ok &= within(fnum(r[f"{s}_emp"]), p, n, z, rt * p)
        for al in cfg["check_alphas"]:
            ok &= within(fnum(r[f"fpr_np_{akey(al)}_emp"]), float(al), n, z, rt * float(al))
        n_tot = {"lo": 0, "hi": 0}
        for side in ("lo", "hi"):
            p = fnum(r[f"tail_{side}_nominal"])
            for i in range(n_strata):
                ns = int(r[f"tail_{side}_stratum{i}_n"])
                n_tot[side] += ns
                if ns > 0:
                    ok &= within(fnum(r[f"tail_{side}_stratum{i}_emp"]), p, ns, zs, rt * p)
        chk.flag("check.csv: stratum counts add up to n_values", n_tot["lo"] == n and n_tot["hi"] == n, w)
        has_stuck = r["design"] == ref     # G1: "for the reference design" (either read setting)
        for dvc, sname in CHECK_STUCK:
            e, p = fnum(r[f"stuck_{dvc}_{sname}_emp"]), fnum(r[f"stuck_{dvc}_{sname}_model"])
            if has_stuck:
                ok &= within(e, p, n, z, rt * min(p, 1.0 - p))
            else:
                chk.flag("check.csv: stuck-at columns empty outside the reference design",
                         np.isnan(e) and np.isnan(p), w)
        chk.flag("check.csv: within_tolerance recomputed from the row's columns", int(r["within_tolerance"]) == int(ok),
                 f"{w}: recomputed {int(ok)}, file {r['within_tolerance']}")


def conv_part(chk, cfg, tabs, expected):
    """Part 4c: rel_change and within_tolerance of every conv.csv row."""
    tol = float(cfg["conv_tol"])
    for cname, dname, t in cfg["conv_points"]:
        for al in cfg["alphas"]:
            expected["conv"].append((cname, dname, tkey(t), akey(al)))
    for r in tabs.raw["conv"]:
        w = f"{r['case']} {r['design']} t/t0={float(r['t_rel']):g} alpha {float(r['alpha']):g}"
        pt, ph = fnum(r["p_law_table"]), fnum(r["p_law_half_spacing"])
        change = ph / pt - 1.0
        chk.flag("conv.csv: rel_change = p_law_half_spacing / p_law_table - 1 (1e-9 abs)",
                 abs(change - fnum(r["rel_change"])) <= 1e-9, f"{w}: {change:+.6g} vs {fnum(r['rel_change']):+.6g}")
        chk.flag("conv.csv: within_tolerance recomputed (|change| <= conv_tol)",
                 int(r["within_tolerance"]) == int(abs(change) <= tol),
                 f"{w}: recomputed {int(abs(change) <= tol)}, file {r['within_tolerance']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="E10 R3 independent check of one run directory.")
    ap.add_argument("--run", required=True, help="run directory, e.g. results/E10/<runstamp>")
    ap.add_argument("--n-dev", type=int, default=1_000_000,
                    help="sampled device pairs per time point in the rebuilt row law (default 10^6, as the protocol)")
    ap.add_argument("--no-law", action="store_true", help="skip the rebuild of the row law (part 3)")
    args = ap.parse_args(argv)

    run = Path(args.run).resolve()
    cj = json.loads((run / "config.json").read_text(encoding="utf-8"))
    plan = cj.get("plan", {})
    cfg = plan.get("e10") or cj["config"]
    smoke = bool(plan.get("smoke", cj.get("cli_args", {}).get("smoke", False)))
    case_list = plan.get("cases") or [list(x) for x in MODEL_CASES]
    designs = [tuple(d) for d in (plan.get("designs") or [list(x) for x in DESIGNS])]
    out_lines = []

    def say(line, keep=False):
        print(line, flush=True)
        if keep:
            out_lines.append(line)

    say(f"# E10 R3 independent check of {relpath(run)} (runstamp {cj.get('runstamp', run.name)}, "
        f"smoke={smoke}; {len(case_list)} cases, {len(designs)} designs)", keep=True)
    chk = Checker()
    check_plan(chk, cj, cfg, plan, smoke)
    tabs = Tables(run)
    chk.flag("csv: every output file present", not tabs.missing, ", ".join(tabs.missing))
    check_partials(chk, run, tabs)

    cases = [CaseModel(i, entry, cfg) for i, entry in enumerate(case_list)]
    n_w = max(int(cfg[k]) for k in ("n_arrays_gauss", "n_arrays_law", "n_arrays_obs", "n_arrays_stuck"))
    W = e9_weights(cfg, n_w)

    expected = gaussian_part(chk, cfg, cases, designs, W, tabs, say)
    design_part(chk, cfg, cases, designs, tabs, expected)
    check_criterion_part(chk, cfg, cases, designs, tabs, expected)
    conv_part(chk, cfg, tabs, expected)
    check_rowsets(chk, tabs, expected)
    if args.no_law:
        chk.flag("row law rebuilt (part 3)", False, "skipped with --no-law")
    else:
        if args.n_dev < 1_000_000:
            chk.note("(info) row law: sampled device pairs per time point", f"{args.n_dev} (protocol 10^6)")
        law_part(chk, cfg, cases, designs, W, tabs, args.n_dev, say)

    lines, ok = chk.lines()
    say("#", keep=True)
    for ln in lines:
        say(ln, keep=True)
    say(f"R3 independent check: {'PASS' if ok else 'FAIL'}", keep=True)
    (run / "independent_check.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"# report written to {relpath(run / 'independent_check.txt')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
