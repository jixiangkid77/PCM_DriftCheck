#!/usr/bin/env python3
"""E10: a detection bound for every rule on the checksum residuals of one read state.

The checksum residuals of a group are linear in its row defects D_i(t). An
observer that knows the stored weights, the device statistics and every row
defect of the group (R or more inferences of one read state suffice) cannot
be beaten by any rule that looks only at the residuals of that read state
after the fault appeared. Given the weights the rows are independent, and a
single faulty device changes one row. For a known faulty row the most
powerful level-alpha test is the Neyman-Pearson test of the row's fault-free
law against the faulted law, so the average over the fault positions of its
power bounds the average detection probability of every such rule, and so
also the detection probability at the worst position.

The fault-free law of a row comes from sampled devices: each stored value is
a differential pair whose density is estimated from sampled device pairs
(programming, drift, one read), and the row density is the convolution of
its pair densities. For the measured and the provisional device statistics,
at alpha = 1 % per group and decision (and over a grid of alpha), I compute:

  - the bound for a soft fault of size delta (data device and checksum device),
    and, as a reference value, the same with the read noise removed;
  - the same under the Gaussian approximation of the row law, for comparison;
  - under the Gaussian approximation, the known-row power with only N*
    inferences seen (N* = 1 is the class of per-inference threshold rules);
  - d_min(t), the fault size at which the bound reaches 90 %;
  - the bound for a device stuck at g_min or g_max (known device, with the
    change of the row variance);
  - under the Gaussian approximation, the known-row power with a pre-fault
    reference of the row defects, and with two read states after the fault;
  - the effect of design measures (c, m, averaged checksum columns, an exact
    digital checksum) with their overhead;
  - a check of the row law against whole rows of sampled devices.

Run from the project root:

    python experiments/E10/E10_detection_bound.py              (full run)
    python experiments/E10/E10_detection_bound.py --smoke      (pipeline check)
    python experiments/E10/E10_detection_bound.py --resume results/E10/<runstamp>

Outputs per run: results/E10/<runstamp>/{config.json, known.csv, alpha.csv,
obs.csv, dmin.csv, stuck.csv, reference.csv, design.csv, sigma_rows.csv,
check.csv, conv.csv, partial/<job>.json}, logs/E10/E10_<runstamp>.log.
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
from scipy.special import ndtr, ndtri  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import drift_model, io_utils, model  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E10_config import DESIGNS, MODEL_CASES, E10Config  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402

ND = NormalDist()


# ---------------------------------------------------------------------------
# device statistics: moments and sampling
# ---------------------------------------------------------------------------

class Measured:
    """One device of a measurement-fitted model: programming, drift and (optionally) one read."""

    def __init__(self, dev, g_min, e10, read=True):
        self.dev, self.g_min, self.read = dev, g_min, read
        z = np.linspace(-e10.z_max, e10.z_max, e10.n_z)
        w = np.exp(-0.5 * z ** 2)
        self.z, self.w = z, w / w.sum()

    def targets(self, v):
        return (self.g_min + (1.0 - self.g_min) * np.maximum(v, 0.0),
                self.g_min + (1.0 - self.g_min) * np.maximum(-v, 0.0))

    def _parts(self, g):
        gp = np.maximum(g[:, None] + self.dev.sigma_prog(g)[:, None] * self.z[None, :], 0.0)
        q = self.dev.q_read(gp) if self.read else np.zeros_like(gp)
        mu, sd = self.dev.nu_params(g)
        nu = np.abs(mu[:, None] + sd[:, None] * self.z[None, :])
        return gp @ self.w, (gp ** 2) @ self.w, (gp ** 2 * q ** 2) @ self.w, nu

    def _ed(self, nu, lt):
        return np.ones(nu.shape[0]) if lt <= 0.0 else np.exp(-nu * lt) @ self.w

    def F(self, t):
        return float(self.dev.read_factor(t)) if self.read else 0.0

    def mv(self, g, t):
        eg, eg2, eq2, nu = self._parts(g)
        lt = math.log(t)
        F = self.F(t)
        m1 = eg * self._ed(nu, lt)
        m2 = (eg2 + F * F * eq2) * self._ed(nu, 2.0 * lt)
        return m1, m2 - m1 ** 2

    def cov(self, g, t, t1, rho):
        eg, eg2, eq2, nu = self._parts(g)
        cross = (eg2 + rho * self.F(t) * self.F(t1) * eq2) * self._ed(nu, math.log(t) + math.log(t1))
        return cross - eg * self._ed(nu, math.log(t)) * eg * self._ed(nu, math.log(t1))

    def sample(self, g, t, shape, rng):
        """Read conductances of devices programmed to target(s) g, broadcast to shape."""
        return self.sample_z(g, t, rng.standard_normal((3,) + tuple(np.atleast_1d(shape))))

    def sample_z(self, g, t, z):
        """The same from given standard normals z = (programming, drift, read)."""
        xi, ze, eta = z
        if np.ndim(g):
            g = np.broadcast_to(g, xi.shape)
        gp = self.dev.program(g, xi)
        G = self.dev.drifted(gp, self.dev.drift_nu(g, ze), t)
        return self.dev.read(gp, G, t, eta) if self.read else G


class Provisional:
    """One device of the provisional model of E1 to E8 (programming spread and drift, no read noise)."""

    def __init__(self, sigma_nu, p):
        self.s, self.p, self.read = sigma_nu, p, False

    def targets(self, v):
        p = self.p
        return p.g_min + p.s_d * np.maximum(v, 0.0), p.g_min + p.s_d * np.maximum(-v, 0.0)

    def F(self, t):
        return 0.0

    def mv(self, g, t):
        m1, m2 = model.cell_moments(np.asarray(g, float), math.log(t), self.s, self.p)
        return m1, m2 - m1 ** 2

    def cov(self, g, t, t1, rho):
        """No read noise, so rho has no effect: E[g0^2 e^{-nu (L + L1)}] - m1(L) m1(L1)."""
        g = np.asarray(g, float)
        m1, _ = model.cell_moments(g, math.log(t), self.s, self.p)
        n1, _ = model.cell_moments(g, math.log(t1), self.s, self.p)
        _, cross = model.cell_moments(g, 0.5 * (math.log(t) + math.log(t1)), self.s, self.p)
        return cross - m1 * n1

    def sample(self, g, t, shape, rng):
        return self.sample_z(g, t, rng.standard_normal((2,) + tuple(np.atleast_1d(shape))))

    def sample_z(self, g, t, z):
        """From given standard normals z = (programming, drift[, unused])."""
        p = self.p
        eps, eta = z[0], z[1]
        if np.ndim(g):
            g = np.broadcast_to(g, eps.shape)
        g0 = np.maximum(g * (1.0 + p.sigma_p * eps), p.g0_floor)
        mu = drift_model.mu_nu(g0, g_min=p.g_min, g_max=p.g_max, nu_hi=p.nu_hi, nu_lo=p.nu_lo)
        nu = np.clip(mu + self.s * eta, p.nu_clip[0], p.nu_clip[1])
        return g0 * t ** (-nu) if t > 1.0 else g0


def stats_of(case, e10, p, read=True):
    name, kind, arg, g_min = case
    return Measured(MODELS[arg], g_min, e10, read) if kind == "measured" else Provisional(arg, p)


def g_min_of(case, p):
    return case[3] if case[1] == "measured" else p.g_min


def t_grid_of(case, e10):
    if case[1] == "provisional":
        return list(e10.prov_t_rel)
    dev = MODELS[case[2]]
    k = int(math.ceil(math.log10(e10.horizon_s / dev.t0_s) - 1e-12))
    return [10.0 ** i for i in range(k + 1)]


def t_s_of(case, t):
    return MODELS[case[2]].t0_s * t if case[1] == "measured" else ""


class Tables:
    """h(v) = E[L | v], Ve(v) = Var[L | v] of a pair storing v, on n_v values of v in [-1, 1].

    The targets of the two devices of every v lie on the grid of the (n_v + 1) / 2 targets of
    v in [0, 1]; the device moments are computed once on that grid.
    """

    def __init__(self, st, e10):
        self.st = st
        n = e10.n_v
        half = (n - 1) // 2
        self.v = np.linspace(-1.0, 1.0, n)
        self.vu = np.linspace(0.0, 1.0, half + 1)
        self.gu = st.targets(self.vu)[0]
        k = np.arange(n)
        self.ip, self.ineg = np.maximum(k - half, 0), np.maximum(half - k, 0)
        self._c = {}

    def dev_mv(self, t):
        if ("mvu", t) not in self._c:
            self._c[("mvu", t)] = self.st.mv(self.gu, t)
        return self._c[("mvu", t)]

    def at(self, t):
        if ("mv", t) not in self._c:
            m1, var = self.dev_mv(t)
            self._c[("mv", t)] = (m1[self.ip] - m1[self.ineg], var[self.ip] + var[self.ineg])
        return self._c[("mv", t)]

    def cov(self, t, t1, rho):
        k = ("cov", t, t1, rho)
        if k not in self._c:
            cu = self.st.cov(self.gu, t, t1, rho)
            self._c[k] = cu[self.ip] + cu[self.ineg]
        return self._c[k]


# ---------------------------------------------------------------------------
# arrays and row statistics
# ---------------------------------------------------------------------------

def weights(e10, a):
    """The logical weights of evaluation array a of E9 (first draw of its device generator)."""
    ss = np.random.SeedSequence([e10.e9_seed_base, e10.e9_branch_eval, e10.m, e10.c, a])
    rng = np.random.default_rng(ss.spawn(4)[0])
    return np.clip(rng.normal(0.0, e10.w_sigma, (e10.R, e10.C)), -1.0, 1.0)


def group_values(W, m, c):
    R, C = W.shape
    K = C // m
    w = W.reshape(R, K, m)
    U = np.clip((c / m) * w.sum(axis=2), -1.0, 1.0)
    return w, U                                           # (R, K, m), (R, K)


def var_parts(tab_ve, v, w, U, lam, k, digital):
    """Row variance (or covariance) given the weights: Ve(U) / k (analog checksum) + lam^2 sum_j Ve(w_j)."""
    data = lam ** 2 * np.interp(w, v, tab_ve).sum(axis=-1)
    ck = 0.0 if digital else np.interp(U, v, tab_ve) / k
    return ck + data


# ---------------------------------------------------------------------------
# row law from sampled devices
# ---------------------------------------------------------------------------

def scales_of(lam, k, digital):
    """Scales at which pair densities are needed: the data part (lam) and the checksum part."""
    s = {float(lam)}
    if not digital:
        s.add(1.0 if k == 1 else 1.0 / k)
    return tuple(sorted(s))


class SampledLaw:
    """Centered pair (and device) densities on a common grid from sampled devices, for one case,
    read setting and time point.

    The pair storing |v| is L = G(target of |v|) - G(target of 0): the first device from one set of
    standard normals, the second from another, the same normals for every table value. Each pair
    (or device) is binned once at every scale it is used at, so a row density is a product of
    pair FFTs without any rescaling of densities."""

    def __init__(self, st, t, dx, n, e10, seed_key, scales, dev_scales=()):
        self.dx, self.n, self.t = dx, n, t
        self.x = (np.arange(n) - n // 2) * dx                       # centered grid, x = 0 at n // 2
        self.omega = 2.0 * math.pi * np.fft.fftfreq(n, dx)
        half = (e10.n_v_table - 1) // 2
        self.vt = np.linspace(0.0, 1.0, half + 1)                   # stored |v| of the table
        gt = st.targets(self.vt)[0]
        m1, _ = st.mv(gt, t)
        rng = np.random.default_rng(np.random.SeedSequence(list(seed_key)))
        z_a = rng.standard_normal((3, e10.n_dev))
        z_b = rng.standard_normal((3, e10.n_dev))
        g_b = st.sample_z(gt[0], t, z_b) - m1[0]                    # inactive device, target of 0
        self.pair = {s_: np.empty((half + 1, n), complex) for s_ in scales}
        self.dev = {s_: np.empty((half + 1, n), complex) for s_ in dev_scales}
        for i, g in enumerate(gt):
            g_a = st.sample_z(g, t, z_a) - m1[i]
            for s_ in scales:
                self.pair[s_][i] = self._binned_fft(s_ * (g_a - g_b))
            for s_ in dev_scales:
                self.dev[s_][i] = self._binned_fft(s_ * g_a)

    def _binned_fft(self, y):
        idx = np.rint(y / self.dx).astype(np.int64)
        ok = np.abs(idx) < self.n // 2
        hist = np.bincount(idx[ok] % self.n, minlength=self.n).astype(float)   # FFT order: x = 0 at 0
        return np.fft.fft(hist / hist.sum())

    def _interp(self, table, av):
        pos = np.asarray(av, float) * (len(self.vt) - 1)
        i0 = np.minimum(np.floor(pos).astype(int), len(self.vt) - 2)
        f = (pos - i0)[..., None]
        return (1.0 - f) * table[i0] + f * table[i0 + 1]

    def pair_fft(self, v, s):
        """FFT of the centered density of s L for a pair storing v (mixture of the two
        neighbouring table values)."""
        v = np.asarray(v, float)
        P = self._interp(self.pair[s], np.abs(v))
        return np.where((v < 0)[..., None], np.conj(P), P)

    def dev_fft_at(self, av, s):
        """FFT of the centered density of s G for one device whose target is that of stored |v| = av."""
        return self._interp(self.dev[s], av)

    def density(self, Fq):
        f = np.fft.fftshift(np.real(np.fft.ifft(Fq)))
        f = np.maximum(f, 0.0)
        return f / (f.sum() * self.dx)


def checksum_fft(law, U, k, digital):
    """FFT of the density of the checksum part of every row: (R, n)."""
    if digital:
        return np.ones((len(U), law.n), complex)
    if k == 1:
        return law.pair_fft(U, 1.0)
    return law.pair_fft(U, 1.0 / k) ** k


def data_fft(law, w, lam, skip=None):
    """FFT of the density of the data part -lam sum_j L_j of every row: (R, n); with skip given,
    column skip[r] is left out of row r."""
    out = np.ones((w.shape[0], law.n), complex)
    for j in range(w.shape[1]):
        Fj = np.conj(law.pair_fft(w[:, j], lam))
        if skip is not None:
            Fj[skip == j] = 1.0
        out *= Fj
    return out


def row_ffts(law, w, U, lam, k, digital):
    """FFT of the centered row density for every row of one group: (R, n)."""
    return checksum_fft(law, U, k, digital) * data_fft(law, w, lam)


def stuck_remainder(law, tab, t, w, U, lam, jstar, label):
    """For one device of every row (k = 1, analog checksum): the FFT of the centered density of the
    rest of the row (the device's partner and every other pair), the device's coefficient in D and
    its mean. label: checksum_pos, checksum_neg, data_pos or data_neg (data: column jstar[r])."""
    dev_m1, _ = tab.dev_mv(t)
    rows = np.arange(w.shape[0])
    is_ck = label.startswith("checksum")
    pos = label.endswith("pos")
    val = U if is_ck else w[rows, jstar]
    coef = (1.0 if pos else -1.0) * (1.0 if is_ck else -lam)
    active = (val >= 0) == pos
    tv = np.where(active, np.abs(val), 0.0)                         # stored |v| giving its target
    tv_p = np.where(active, 0.0, np.abs(val))                       # the same for its partner
    m1_f = np.interp(tv, tab.vu, dev_m1)
    pcoef = -coef                                                   # the partner's coefficient in D
    Fp = law.dev_fft_at(tv_p, abs(pcoef))
    if pcoef < 0:
        Fp = np.conj(Fp)
    if is_ck:
        Frem = data_fft(law, w, lam) * Fp
    else:
        Frem = law.pair_fft(U, 1.0) * data_fft(law, w, lam, skip=jstar) * Fp
    return Frem, coef, m1_f


def np_powers(f, x, dx, shifts, alphas, f1_list=None, s_row=None, window=12.0, cap=15.0):
    """Most powerful level-alpha test of the density f against the equal mixture of f(x - a) and
    f(x + a) (or against each density in f1_list): power for every shift (or f1) and alpha, with
    a randomized boundary so that the size is exactly alpha. With s_row given, a shift larger than
    cap * s_row counts as detected with probability 1, and each shift uses the window
    |x| <= window * s_row + a."""
    nrow = len(shifts) if f1_list is None else len(f1_list)
    out = np.empty((nrow, len(alphas)))
    for i in range(nrow):
        if f1_list is None:
            a = shifts[i]
            if s_row is not None and a > cap * s_row:
                out[i, :] = 1.0
                continue
            if s_row is not None:
                win = np.abs(x) <= window * s_row + a
                xw, fw = x[win], f[win]
            else:
                xw, fw = x, f
            f1 = 0.5 * (np.interp(xw - a, xw, fw, left=0.0, right=0.0) +
                        np.interp(xw + a, xw, fw, left=0.0, right=0.0))
        else:
            fw = f
            f1 = f1_list[i]
        f0 = fw * dx
        f1 = f1 * dx
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.where(f0 > 0, f1 / np.where(f0 > 0, f0, 1.0), np.where(f1 > 0, np.inf, 0.0))
        order = np.argsort(-lr, kind="stable")
        c0 = np.cumsum(f0[order])
        c1 = np.cumsum(f1[order])
        for j, al in enumerate(alphas):
            kk = int(np.searchsorted(c0, al, side="left"))
            if kk >= len(c0):
                out[i, j] = c1[-1]
                continue
            prev0 = c0[kk - 1] if kk > 0 else 0.0
            prev1 = c1[kk - 1] if kk > 0 else 0.0
            frac = (al - prev0) / f0[order[kk]] if f0[order[kk]] > 0 else 0.0
            out[i, j] = prev1 + frac * f1[order[kk]]
    return out


def p_two_sided(d, za):
    d = np.asarray(d, float)
    return ndtr(d - za) + ndtr(-za - d)


def solve_dmin(pfun, target, lo=1e-5, hi=1e4):
    """Smallest delta with pfun(delta) >= target (pfun increasing): (value, flag), flag 'floor' if
    reached already at lo, 'inf' if not reached by hi."""
    if pfun(lo) >= target:
        return lo, "floor"
    if pfun(hi) < target:
        return float("inf"), "inf"
    a, b = math.log(lo), math.log(hi)
    for _ in range(80):
        mid = 0.5 * (a + b)
        if pfun(math.exp(mid)) >= target:
            b = mid
        else:
            a = mid
    return math.exp(b), ""


def interp_dmin(deltas, ps, target):
    """d_min from a power curve on a delta grid: linear interpolation of Phi^-1(p) against log delta."""
    deltas, ps = np.asarray(deltas, float), np.clip(np.asarray(ps, float), 1e-12, 1 - 1e-12)
    above = np.nonzero(ps >= target)[0]
    if len(above) == 0:
        return float("inf"), "inf"
    i = above[0]
    if i == 0:
        return float(deltas[0]), "floor"
    z0, z1, zt = ndtri(ps[i - 1]), ndtri(ps[i]), ndtri(target)
    x0, x1 = math.log(deltas[i - 1]), math.log(deltas[i])
    return math.exp(x0 + (zt - z0) / (z1 - z0) * (x1 - x0)), ""


def grid_of(e10, sig_med, spread_max, a_max):
    dx = sig_med / e10.dx_per_sigma
    half = e10.half_range_sigma * spread_max + a_max
    n = int(2 * math.ceil(half / dx))
    n = 1 << int(math.ceil(math.log2(max(n, 256))))
    return dx, n


# ---------------------------------------------------------------------------
# one case or design
# ---------------------------------------------------------------------------

def run_case(ci, case, design, e10, p, Ws, log, full):
    """Bounds for one case and design; full = also the no-read law, stuck-at faults and the reference."""
    tc = time.perf_counter()
    name = case[0]
    dname, m, c, k, digital = design
    lam = c / m
    za = ND.inv_cdf(1.0 - e10.alpha / 2.0)
    ia = list(e10.alphas).index(e10.alpha)
    t_grid = t_grid_of(case, e10)
    out = {k_: [] for k_ in ("known", "alpha", "obs", "dmin", "stuck", "reference", "sigma")}
    faults = ("data",) if digital else ("data", "checksum")
    reads = ("one_read", "no_read") if (full and case[1] == "measured") else ("one_read",)
    wU_g = [group_values(W, m, c) for W in Ws[: e10.n_arrays_gauss]]
    orng = np.random.default_rng(np.random.SeedSequence([e10.seed_base, e10.branch_obs, ci, m, c, k, int(digital)]))
    Xs = [orng.random((e10.n_x, e10.R, e10.R)) for _ in range(e10.n_arrays_obs)]
    scales = {"data": lam, "checksum": 1.0 / k}
    pair_scales = scales_of(lam, k, digital)
    kw = {"window": e10.window_sigma, "cap": e10.cap_sigma}

    for ri, read in enumerate(reads):
        st = stats_of(case, e10, p, read=(read == "one_read"))
        tab = Tables(st, e10)
        v = tab.v
        for ti, t in enumerate(t_grid):
            h, ve = tab.at(t)
            var_g = np.stack([var_parts(ve, v, w, U, lam, k, digital) for w, U in wU_g])      # (A, R, K)
            sig_g = np.sqrt(var_g)
            col_sd = np.sqrt(np.stack([np.interp(w, v, ve).sum(axis=0) for w, U in wU_g]))
            pair_sd = np.sqrt(np.concatenate([np.interp(w, v, ve).ravel() for w, U in wU_g]))
            law_rows = sig_g[: e10.n_arrays_law, :, 0]                                  # (A_e, R)
            sig_med = float(np.median(law_rows))
            if read == "one_read":
                out["sigma"].append({"case": name, "design": dname, "t_rel": t, "t_s": t_s_of(case, t),
                                     "sigma_p10": float(np.percentile(sig_g, 10)),
                                     "sigma_p50": float(np.median(sig_g)),
                                     "sigma_p90": float(np.percentile(sig_g, 90)),
                                     "col_sd_p50": float(np.median(col_sd)),
                                     "pair_sd_p50": float(np.median(pair_sd))})
            deltas = {f_: np.array([d * sig_med / scales[f_] for d in e10.d_grid]) for f_ in faults}
            # shifts above cap_sigma row spreads count as detected and need no grid
            a_cap = e10.cap_sigma * float(law_rows.max())
            a_max = min(max(max(float(deltas[f_][-1]) * scales[f_], scales[f_]) for f_ in faults), a_cap)
            stuck_here = full and read == "one_read"
            a_grid = max(a_max, e10.stuck_range) if stuck_here else a_max
            dx, n = grid_of(e10, sig_med, max(float(np.sqrt(ve.max())), float(law_rows.max())), a_grid)
            law = SampledLaw(st, t, dx, n, e10, [e10.seed_base, e10.branch_table, ci, ri, ti], pair_scales,
                             tuple(sorted({1.0, float(lam)})) if stuck_here else ())
            pw = {f_: [] for f_ in faults}
            pw1 = {f_: [] for f_ in faults}
            sd_dev = []
            for a_i in range(e10.n_arrays_law):
                w3, U2 = wU_g[a_i]
                w, U = w3[:, 0, :], U2[:, 0]
                Fr = row_ffts(law, w, U, lam, k, digital)
                for r in range(e10.R):
                    f = law.density(Fr[r])
                    s_r = float(law_rows[a_i, r])
                    sd_dev.append(math.sqrt(float(np.sum(f * law.x ** 2)) * dx) / s_r - 1.0)
                    for f_ in faults:
                        pw[f_].append(np_powers(f, law.x, dx, scales[f_] * deltas[f_], e10.alphas, s_row=s_r, **kw))
                        pw1[f_].append(np_powers(f, law.x, dx, [scales[f_]], e10.alphas, s_row=s_r, **kw)[0])
            # finite observation (Gaussian): g_i for every N*, the same for both fault types
            gqs = {}
            inv_obs = 1.0 / sig_g[: e10.n_arrays_obs, :, 0].ravel()
            if read == "one_read":
                for N in e10.n_obs:
                    gl = []
                    for gi in range(e10.n_arrays_obs):
                        s2 = sig_g[gi, :, 0] ** 2
                        X = Xs[gi][:, :N, :]
                        S = np.einsum("bnr,r,bmr->bnm", X, s2, X)
                        SX = np.linalg.solve(S, X)
                        gl.append((X * SX).sum(axis=1).ravel())
                    gqs[N] = np.sqrt(np.concatenate(gl))
            for f_ in faults:
                P = np.mean(pw[f_], axis=0)                                                 # (n_delta, n_alpha)
                P1 = np.mean(pw1[f_], axis=0)                                               # (n_alpha,)
                worst = float(np.array(pw1[f_])[:, ia].reshape(e10.n_arrays_law, e10.R).min(axis=1).mean())
                sc = scales[f_]
                inv_e = 1.0 / law_rows.ravel()
                inv_g = 1.0 / sig_g.ravel()

                def pg(delta, inv=inv_g, sc=sc):
                    return float(p_two_sided(sc * delta * inv, za).mean())

                def pge(delta, inv=inv_e, sc=sc):
                    return float(p_two_sided(sc * delta * inv, za).mean())

                pge_grid = []
                for di, delta in enumerate(deltas[f_]):
                    pge_grid.append(pge(delta))
                    out["known"].append({"case": name, "design": dname, "read": read, "t_rel": t, "fault": f_,
                                         "delta": float(delta), "p_law": float(P[di, ia]),
                                         "p_gauss_same_rows": pge_grid[-1], "p_gauss": pg(delta)})
                dm = {}
                for j, al in enumerate(e10.alphas):
                    dm[al] = interp_dmin(deltas[f_], P[:, j], e10.target_power)
                    out["alpha"].append({"case": name, "design": dname, "read": read, "t_rel": t, "fault": f_,
                                         "alpha": al, "p_law_at1": float(P1[j]), "dmin_law": dm[al][0],
                                         "dmin_law_flag": dm[al][1]})
                dg, dgf = solve_dmin(pg, e10.target_power)
                dge, dgef = solve_dmin(pge, e10.target_power)
                dgg, dggf = interp_dmin(deltas[f_], pge_grid, e10.target_power)
                dgo, dgof = solve_dmin(lambda d_, sc=sc: float(p_two_sided(sc * d_ * inv_obs, za).mean()),
                                       e10.target_power)
                row = {"case": name, "design": dname, "read": read, "t_rel": t, "t_s": t_s_of(case, t),
                       "fault": f_, "dmin_law": dm[e10.alpha][0], "dmin_law_flag": dm[e10.alpha][1],
                       "dmin_gauss": dg, "dmin_gauss_flag": dgf,
                       "dmin_gauss_same_rows": dge, "dmin_gauss_same_rows_flag": dgef,
                       "dmin_gauss_same_rows_grid": dgg, "dmin_gauss_same_rows_grid_flag": dggf,
                       "dmin_gauss_obs_rows": dgo, "dmin_gauss_obs_rows_flag": dgof,
                       "p_law_at1": float(P1[ia]), "p_law_worst_at1": worst, "p_gauss_at1": pg(1.0),
                       "law_sd_dev_max": float(np.max(np.abs(sd_dev))), "law_sd_dev_mean": float(np.mean(sd_dev)),
                       "col_sd_p50": float(np.median(col_sd)), "pair_sd_p50": float(np.median(pair_sd))}
                for N, gq in gqs.items():
                    def po(delta, gq=gq, sc=sc):
                        return float(p_two_sided(sc * delta * gq, za).mean())

                    dval, dflag = solve_dmin(po, e10.target_power)
                    row[f"dmin_obs_{N}"] = dval
                    out["obs"].append({"case": name, "design": dname, "t_rel": t, "fault": f_, "n_obs": N,
                                       "p_at1": po(1.0), "dmin": dval, "dmin_flag": dflag})
                out["dmin"].append(row)
            if stuck_here:
                out["stuck"] += stuck_rows(ci, case, e10, p, tab, law, wU_g, t, lam, dx)
                if t > 1.0:
                    out["reference"] += reference_rows(case, st, tab, wU_g, t, lam, k, digital, za, faults,
                                                       scales, e10)
            log.info("case %s design %s %s t/t0 %g: grid %d x %.3g, median row spread %.4g; %.1f s", name, dname,
                     read, t, n, dx, sig_med, time.perf_counter() - tc)
    return out


STUCK_LABELS = ("checksum_pos", "checksum_neg", "data_pos", "data_neg")


def stuck_rows(ci, case, e10, p, tab, law, wU_g, t, lam, dx):
    """Bound for one device stuck at g_min or at g_max (no drift), the device and the value known.

    In coordinates centered on the fault-free row mean, the faulted row is the rest of the row
    (the partner device and every other pair) shifted by coef (s - m1), coef the device's
    coefficient in D."""
    v = tab.v
    _, ve = tab.at(t)
    gmin = g_min_of(case, p)
    stuck_vals = (("g_min", gmin), ("g_max", 1.0))
    rng = np.random.default_rng(np.random.SeedSequence([e10.seed_base, e10.branch_stuck, ci,
                                                        int(round(math.log10(t)))]))
    za1 = ND.inv_cdf(1.0 - e10.alpha)
    acc = {}
    for a_i in range(e10.n_arrays_stuck):
        w3, U2 = wU_g[a_i]
        w, U = w3[:, 0, :], U2[:, 0]
        m = w.shape[1]
        jstar = rng.integers(0, m, e10.R)
        s_rows = np.sqrt(var_parts(ve, v, w, U, lam, 1, False))
        F0 = row_ffts(law, w, U, lam, 1, False)
        rem = {lab: stuck_remainder(law, tab, t, w, U, lam, jstar, lab) for lab in STUCK_LABELS}
        for r in range(e10.R):
            f = law.density(F0[r])
            s_r = float(s_rows[r])
            win = np.abs(law.x) <= min(law.x[-1], e10.window_sigma * s_r + e10.stuck_range)
            xw, fw = law.x[win], f[win]
            for lab in STUCK_LABELS:
                Frem, coef, m1_f = rem[lab]
                frem = law.density(Frem[r])
                for sname, s in stuck_vals:
                    shift = coef * (s - float(m1_f[r]))
                    f1 = np.interp(xw - shift, law.x, frem, left=0.0, right=0.0)
                    pe = np_powers(fw, xw, dx, None, [e10.alpha], f1_list=[f1])[0, 0]
                    pg = float(ndtr(abs(shift) / s_r - za1))
                    a = acc.setdefault((lab, sname), [[], [], []])
                    a[0].append(pe)
                    a[1].append(pg)
                    a[2].append(abs(shift))
    return [{"case": case[0], "t_rel": t, "t_s": t_s_of(case, t), "device": lab, "stuck_at": sname,
             "mean_abs_shift": float(np.mean(a[2])), "p_law": float(np.mean(a[0])),
             "near_alpha": int(np.mean(a[0]) < 2.0 * e10.alpha),
             "p_gauss_shift_one_sided": float(np.mean(a[1]))} for (lab, sname), a in acc.items()]


def reference_rows(case, st, tab, wU_g, t, lam, k, digital, za, faults, scales, e10):
    """Gaussian known-row power with a pre-fault reference at t1, and with two read states (t1, t)."""
    v = tab.v
    _, ve = tab.at(t)
    rows = []
    for t1_kind in e10.ref_t1:
        t1 = 1.0 if t1_kind == "t0" else t / 10.0
        if t1_kind == "decade" and t1 == 1.0:
            continue                                                 # the same as t1 = t0
        _, ve1 = tab.at(t1)
        rhos = {"0": 0.0, "F": (st.F(t1) / st.F(t)) if st.F(t) > 0 else 0.0, "1": 1.0}
        if case[1] == "provisional":
            rhos = {"0": 0.0}                                        # no read noise: rho has no effect
        for rk in e10.ref_rho:
            if rk not in rhos:
                continue
            rho = rhos[rk]
            cv = tab.cov(t, t1, rho)
            var_t = np.stack([var_parts(ve, v, w, U, lam, k, digital) for w, U in wU_g])
            var_1 = np.stack([var_parts(ve1, v, w, U, lam, k, digital) for w, U in wU_g])
            cov_ = np.stack([var_parts(cv, v, w, U, lam, k, digital) for w, U in wU_g])
            vc = np.maximum(var_t - cov_ ** 2 / var_1, 1e-30 * var_t)
            det = np.maximum(var_t * var_1 - cov_ ** 2, 1e-30 * var_t * var_1)
            two = np.maximum((var_t + var_1 - 2.0 * cov_) / det, 0.0)   # 1' S^-1 1 for the same shift at both
            for f_ in faults:
                sc = scales[f_]
                inv_ref = 1.0 / np.sqrt(vc.ravel())
                g_two = np.sqrt(two.ravel())

                def pr(delta, sc=sc, q=inv_ref):
                    return float(p_two_sided(sc * delta * q, za).mean())

                def p2(delta, sc=sc, q=g_two):
                    return float(p_two_sided(sc * delta * q, za).mean())

                d_r, f_r = solve_dmin(pr, e10.target_power)
                d_2, f_2 = solve_dmin(p2, e10.target_power)
                rows.append({"case": case[0], "t_rel": t, "t_s": t_s_of(case, t), "t1_rel": t1, "rho_kind": rk,
                             "rho": rho, "fault": f_,
                             "sigma_ratio_p50": float(np.median(np.sqrt(vc / var_t))),
                             "dmin_reference": d_r, "dmin_reference_flag": f_r, "p_reference_at1": pr(1.0),
                             "dmin_two_reads": d_2, "dmin_two_reads_flag": f_2, "p_two_reads_at1": p2(1.0)})
    return rows


# ---------------------------------------------------------------------------
# check of the row law against whole rows of sampled devices
# ---------------------------------------------------------------------------

def np_region(f0, f1, dx, alpha):
    """Most powerful level-alpha test of f0 against f1 on the grid, in the bin order of np_powers:
    the rejection probability of every bin (1 for the bins before the boundary, the randomization
    at the boundary bin, 0 after it) and the power under f1."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where(f0 > 0, f1 / np.where(f0 > 0, f0, 1.0), np.where(f1 > 0, np.inf, 0.0))
    order = np.argsort(-lr, kind="stable")
    c0 = np.cumsum(f0[order] * dx)
    kk = int(np.searchsorted(c0, alpha))
    frac = (alpha - (c0[kk - 1] if kk > 0 else 0.0)) / (f0[order[kk]] * dx)
    rp = np.zeros(len(f0))
    rp[order[:kk]] = 1.0
    rp[order[kk]] = frac
    power = float(np.sum(f1 * rp) * dx)
    return rp, power


def rejections(y, region, dx, n):
    """Expected number of rejections of the randomized test for the values y."""
    rp, _ = region
    i = np.clip(np.rint(y / dx).astype(int) + n // 2, 0, n - 1)
    return float(np.sum(rp[i]))


def run_check(ci, case, design, read, e10, p, Ws, log):
    tc = time.perf_counter()
    dname, m, c, k, digital = design
    lam = c / m
    ri = ("one_read", "no_read").index(read)
    di = DESIGNS.index(design)
    st = stats_of(case, e10, p, read=(read == "one_read"))
    edges = (0.0,) + tuple(e10.check_strata) + (np.inf,)
    tab = Tables(st, e10)
    v = tab.v
    rows = []
    q = {"lo": 0.005, "hi": 0.995, "lo2": 0.0005, "hi2": 0.9995}
    # stuck-at tests on the reference design: a checksum device stuck at g_min, a data device at g_max
    ref_design = (m, c, k, digital) == (e10.m, e10.c, 1, False)
    stuck_tests = (("checksum_pos", "g_min", g_min_of(case, p)), ("data_pos", "g_max", 1.0)) if ref_design else ()
    for ti, t in enumerate(t_grid_of(case, e10)):
        h, ve = tab.at(t)
        wU = [group_values(W, m, c) for W in Ws[: e10.check_arrays]]
        sig = np.stack([np.sqrt(var_parts(ve, v, w[:, 0, :], U[:, 0], lam, k, digital)) for w, U in wU])
        sig_med = float(np.median(sig))
        a = lam * 1.0
        dx, n = grid_of(e10, sig_med, max(float(np.sqrt(ve.max())), float(sig.max())),
                        max(a, e10.stuck_range) if ref_design else a)
        law = SampledLaw(st, t, dx, n, e10, [e10.seed_base, e10.branch_table, ci, 100 + 100 * ri + di, ti],
                         scales_of(lam, k, digital), tuple(sorted({1.0, float(lam)})) if ref_design else ())
        x_edge = law.x + 0.5 * dx                                    # cdf at the right edge of each bin
        tails = {kq: 0.0 for kq in q}
        n_tot = 0
        n_s = len(edges) - 1
        tails_s = {kq: np.zeros(n_s) for kq in ("lo", "hi")}
        n_tot_s = np.zeros(n_s)
        fpr_hits = {al: 0.0 for al in e10.check_alphas}
        pow_hits, pow_model = 0.0, []
        st_hits = {lab: 0.0 for lab, _, _ in stuck_tests}
        st_model = {lab: [] for lab, _, _ in stuck_tests}
        for a_i, (w3, U2) in enumerate(wU):
            w, U = w3[:, 0, :], U2[:, 0]
            Fr = row_ffts(law, w, U, lam, k, digital)
            rng = np.random.default_rng(np.random.SeedSequence([e10.seed_base, e10.branch_check, ci, di, ri,
                                                                ti, a_i]))
            stratum = np.searchsorted(edges, np.abs(U), side="right") - 1
            vals = np.concatenate([w, U[:, None]], axis=1)          # (R, m + 1), checksum last
            gp_t, gn_t = st.targets(vals)
            shape = (e10.check_reps,) + gp_t.shape
            Gp = st.sample(gp_t, t, shape, rng)
            Gn = st.sample(gn_t, t, shape, rng)
            L = Gp - Gn
            if digital:
                ck = 0.0
            elif k > 1:
                extra = [st.sample(gp_t[:, m], t, (e10.check_reps, e10.R), rng) -
                         st.sample(gn_t[:, m], t, (e10.check_reps, e10.R), rng) for _ in range(k - 1)]
                ck = np.mean([L[:, :, m]] + extra, axis=0)
            else:
                ck = L[:, :, m]
            mu = (0.0 if digital else np.interp(U, v, h)) - lam * np.interp(w, v, h).sum(axis=1)
            D = ck - lam * L[:, :, :m].sum(axis=2) - mu[None, :]       # centered row defects (reps, R)
            sgn = np.where(rng.integers(0, 2, D.shape) == 0, 1.0, -1.0)
            jstar = np.zeros(e10.R, dtype=int)                        # stuck data device: column 0
            rem = {lab: stuck_remainder(law, tab, t, w, U, lam, jstar, lab) for lab, _, _ in stuck_tests}
            for r in range(e10.R):
                f = law.density(Fr[r])
                cdf = np.cumsum(f) * dx
                xs = D[:, r]
                for kq, pq in q.items():
                    qv = float(np.interp(pq, cdf, x_edge))
                    cnt = float(np.sum(xs < qv)) if pq < 0.5 else float(np.sum(xs > qv))
                    tails[kq] += cnt
                    if kq in tails_s:
                        tails_s[kq][stratum[r]] += cnt
                n_tot += len(xs)
                n_tot_s[stratum[r]] += len(xs)
                f1 = 0.5 * (np.interp(law.x - a, law.x, f, left=0.0, right=0.0) +
                            np.interp(law.x + a, law.x, f, left=0.0, right=0.0))
                for al in e10.check_alphas:
                    reg = np_region(f, f1, dx, al)
                    fpr_hits[al] += rejections(xs, reg, dx, n)
                    if al == e10.alpha:
                        pow_model.append(reg[1])
                        pow_hits += rejections(xs + sgn[:, r] * a, reg, dx, n)
                for lab, sname, s in stuck_tests:
                    Frem, coef, m1_f = rem[lab]
                    shift = coef * (s - float(m1_f[r]))
                    f1s = np.interp(law.x - shift, law.x, law.density(Frem[r]), left=0.0, right=0.0)
                    reg = np_region(f, f1s, dx, e10.alpha)
                    st_model[lab].append(reg[1])
                    g_dev = Gp[:, r, m] if lab == "checksum_pos" else Gp[:, r, 0]
                    st_hits[lab] += rejections(xs + coef * (s - g_dev), reg, dx, n)
        row = {"case": case[0], "design": dname, "read": read, "t_rel": t, "n_values": n_tot}
        ok = True
        z = e10.check_z
        for kq, pq in q.items():
            nom = min(pq, 1 - pq)
            emp = tails[kq] / n_tot
            se = math.sqrt(nom * (1 - nom) / n_tot)
            row[f"tail_{kq}_nominal"] = nom
            row[f"tail_{kq}_emp"] = emp
            ok &= abs(emp - nom) <= max(z * se, e10.check_rel_tol * nom)
        for kq in ("lo", "hi"):                                       # 0.5 % tails per |U| stratum
            nom = q["lo"]
            for si in range(n_s):
                ns = n_tot_s[si]
                emp = tails_s[kq][si] / ns if ns else float("nan")
                row[f"tail_{kq}_stratum{si}_n"] = int(ns)
                row[f"tail_{kq}_stratum{si}_emp"] = emp
                if ns:
                    ok &= abs(emp - nom) <= max(e10.check_z_strata * math.sqrt(nom * (1 - nom) / ns),
                                                e10.check_rel_tol * nom)
        for al in e10.check_alphas:
            fpr = fpr_hits[al] / n_tot
            row[f"fpr_np_{al:g}_emp"] = fpr
            ok &= abs(fpr - al) <= max(z * math.sqrt(al * (1 - al) / n_tot), e10.check_rel_tol * al)
        row.update({"power_np_emp": pow_hits / n_tot, "power_np_model": float(np.mean(pow_model))})
        for lab, sname, s in stuck_tests:
            pm = float(np.mean(st_model[lab]))
            pe = st_hits[lab] / n_tot
            row[f"stuck_{lab}_{sname}_emp"] = pe
            row[f"stuck_{lab}_{sname}_model"] = pm
            ok &= abs(pe - pm) <= max(z * math.sqrt(pm * (1 - pm) / n_tot), e10.check_rel_tol * min(pm, 1 - pm))
        row["within_tolerance"] = int(ok)
        rows.append(row)
    log.info("check %s %s %s: %d time points; %.1f s", case[0], dname, read, len(rows), time.perf_counter() - tc)
    return rows


def run_conv(e10, p, Ws, log):
    """Averaged bound (data device, full scale, every alpha) with the pair table and with its
    spacing halved, from the same device samples."""
    tc = time.perf_counter()
    cases = {c_[0]: (ci, c_) for ci, c_ in enumerate(MODEL_CASES)}
    dmeta = {d[0]: d for d in DESIGNS}
    fine = dataclasses.replace(e10, n_v_table=2 * e10.n_v_table - 1)
    rows = []
    for pi, (cn, dn, t) in enumerate(e10.conv_points):
        ci, case = cases[cn]
        design = dmeta[dn]
        _, m, c, k, digital = design
        lam = c / m
        st = stats_of(case, e10, p)
        tab = Tables(st, e10)
        v = tab.v
        _, ve = tab.at(t)
        wU = [group_values(W, m, c) for W in Ws[: e10.n_arrays_law]]
        sig = np.stack([np.sqrt(var_parts(ve, v, w[:, 0, :], U[:, 0], lam, k, digital)) for w, U in wU])
        dx, n = grid_of(e10, float(np.median(sig)), max(float(np.sqrt(ve.max())), float(sig.max())), lam)
        P = {}
        for tag, cfg in (("table", e10), ("half_spacing", fine)):
            law = SampledLaw(st, t, dx, n, cfg, [e10.seed_base, e10.branch_table, ci, 300 + pi], scales_of(lam, k, digital))
            pw = []
            for a_i, (w3, U2) in enumerate(wU):
                w, U = w3[:, 0, :], U2[:, 0]
                Fr = row_ffts(law, w, U, lam, k, digital)
                for r in range(e10.R):
                    pw.append(np_powers(law.density(Fr[r]), law.x, dx, [lam], e10.alphas, s_row=float(sig[a_i, r]),
                                        window=e10.window_sigma, cap=e10.cap_sigma)[0])
            P[tag] = np.mean(pw, axis=0)
        for j, al in enumerate(e10.alphas):
            rel = float(P["half_spacing"][j] / P["table"][j] - 1.0)
            rows.append({"case": cn, "design": dn, "t_rel": t, "alpha": al, "p_law_table": float(P["table"][j]),
                         "p_law_half_spacing": float(P["half_spacing"][j]), "rel_change": rel,
                         "within_tolerance": int(abs(rel) <= e10.conv_tol)})
    log.info("table spacing: %d points; %.1f s", len(e10.conv_points), time.perf_counter() - tc)
    return rows


# ---------------------------------------------------------------------------

def file_hashes(paths):
    return {Path(q).relative_to(ROOT).as_posix():
            hashlib.sha256(Path(q).read_bytes()).hexdigest() if Path(q).exists() else None for q in paths}


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        keys = list(dict.fromkeys(k_ for r in rows for k_ in r))     # every column, first-seen order
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E10")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()

    e10 = E10Config()
    if args.smoke:
        e10 = dataclasses.replace(e10, n_arrays_gauss=6, n_arrays_law=1, n_arrays_obs=2, n_x=4, n_arrays_stuck=1,
                                  n_dev=50_000, check_arrays=1, check_reps=40, prov_t_rel=(1.0, 1e4, 1e8),
                                  horizon_s=2.0e4, d_grid=tuple(round(0.05 * 500.0 ** (i / 7), 12) for i in range(8)))
    p = physics_params(E1Config())
    inputs = [ROOT / "experiments" / n for n in (
        "E10/E10_detection_bound.py", "E10/E10_config.py", "E10/E10_protocol.md", "E10/independent/e10_check.py",
        "E1/E1_config.py", "E3/E3_config.py", "E3/E3_validity_domain_scan.py", "E9/E9_config.py")] + \
        sorted((ROOT / "src" / "pcm_drift").glob("*.py"))
    h0 = file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E10: input files missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    cases = {c_[0]: (ci, c_) for ci, c_ in enumerate(MODEL_CASES)}
    dmeta = {d[0]: d for d in DESIGNS}
    jobs = [("case", ci, case, DESIGNS[0]) for ci, case in enumerate(MODEL_CASES)] + \
           [("design", 0, MODEL_CASES[0], d) for d in DESIGNS[1:]] + \
           [("check", cases[cn][0], cases[cn][1], (dmeta[dn], rd)) for cn, dn, rd in e10.check_jobs] + \
           [("conv", 0, MODEL_CASES[0], None)]
    plan = {"e10": json.loads(json.dumps(dataclasses.asdict(e10))), "cases": json.loads(json.dumps(MODEL_CASES)),
            "designs": json.loads(json.dumps(DESIGNS)), "smoke": args.smoke}

    prev = None
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        root = run_dir.parent.parent.parent if run_dir.parent.parent.name.lower() == "results" \
            else run_dir.parent.parent
        log = io_utils.get_logger("E10", root / "logs" / "E10" / f"E10_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            diff = [k_ for k_ in h0 if prev["input_sha256"].get(k_) != h0[k_]]
            log.info("E10 run %s: resume refused; differs from config.json: %s", runstamp,
                     ", ".join((["plan"] if prev["plan"] != plan else []) + diff))
            return 1
        log.info("E10 run %s resumed", runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp="E10", suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger("E10", paths.logs / f"E10_{runstamp}.log")
        log.info("E10 run %s starting (smoke=%s, %d jobs)", runstamp, args.smoke, len(jobs))
        snap = io_utils.config_snapshot(e10, vars(args), {"runstamp": runstamp, "plan": plan,
                                                          "pcm_drift_version": pcm_drift.__version__,
                                                          "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t_start = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    Ws = [weights(e10, a) for a in range(max(e10.n_arrays_gauss, e10.check_arrays))]

    def tag_of(kind, case, design):
        if kind == "conv":
            return "conv"
        if kind == "check":
            return f"check_{case[0]}_{design[0][0]}" + ("_no_read" if design[1] == "no_read" else "")
        return f"{kind}_{case[0]}" + (f"_{design[0]}" if kind == "design" else "")

    for kind, ci, case, design in jobs:
        tag = tag_of(kind, case, design)
        part = run_dir / "partial" / f"{tag}.json"
        if part.exists():
            log.info("%s: kept from an earlier segment", tag)
            continue
        if kind == "check":
            res = {"check": run_check(ci, case, design[0], design[1], e10, p, Ws, log)}
        elif kind == "conv":
            res = {"conv": run_conv(e10, p, Ws, log)}
        else:
            res = run_case(ci, case, design, e10, p, Ws, log, full=(kind == "case"))
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps(res), encoding="utf-8")
        tmp.replace(part)

    names = ("known", "alpha", "obs", "dmin", "stuck", "reference", "sigma", "check", "conv")
    agg = {k_: [] for k_ in names}
    for kind, ci, case, design in jobs:
        d = json.loads((run_dir / "partial" / f"{tag_of(kind, case, design)}.json").read_text(encoding="utf-8"))
        for k_, v_ in d.items():
            agg[k_] += v_
    design_rows = []
    for r in agg["dmin"]:
        if r["case"] == MODEL_CASES[0][0] and r["read"] == "one_read":
            dn, m, c, k, digital = dmeta[r["design"]]
            K = e10.C // m
            design_rows.append({
                "design": dn, "m": m, "c": c, "k": k, "digital_checksum": int(digital),
                "extra_analog_cells_per_data_column": 0.0 if digital else k / m,
                "digital_macs_per_array_and_inference": e10.R * K if digital else 0,
                "digital_macs_share_of_mvm": 1.0 / m if digital else 0.0,
                "digital_checksum_words_per_array": e10.R * K if digital else 0,
                "adc_conversions_per_group": 0 if digital else k,
                **{k2: r[k2] for k2 in ("t_rel", "t_s", "fault", "dmin_law", "dmin_law_flag", "dmin_gauss",
                                         "p_law_at1", "p_law_worst_at1", "p_gauss_at1", "dmin_obs_1",
                                         "dmin_obs_20", "dmin_obs_128")}})
    for name, rows in (("known", agg["known"]), ("alpha", agg["alpha"]), ("obs", agg["obs"]),
                       ("dmin", agg["dmin"]), ("stuck", agg["stuck"]), ("reference", agg["reference"]),
                       ("design", design_rows), ("sigma_rows", agg["sigma"]), ("check", agg["check"]),
                       ("conv", agg["conv"])):
        write_csv(run_dir / f"{name}.csv", rows)
    log.info("written: known.csv (%d rows), alpha.csv (%d), obs.csv (%d), dmin.csv (%d), stuck.csv (%d), "
             "reference.csv (%d), design.csv (%d), sigma_rows.csv (%d), check.csv (%d), conv.csv (%d)",
             *[len(x) for x in (agg["known"], agg["alpha"], agg["obs"], agg["dmin"], agg["stuck"],
                                agg["reference"], design_rows, agg["sigma"], agg["check"], agg["conv"])])

    def fmt(x):
        return "inf" if x == float("inf") else f"{x:.3g}"

    for case in MODEL_CASES:
        rs = [r for r in agg["dmin"] if r["case"] == case[0] and r["design"] == DESIGNS[0][0]
              and r["fault"] == "data" and r["read"] == "one_read"]
        if rs:
            log.info("%s, data device, one read state: bound at full scale %s (Gaussian %s); d_min %s "
                     "(Gaussian %s; 1 inference %s; 20 inferences %s), over t/t0 = %s..%s", case[0],
                     "/".join(f"{r['p_law_at1']:.3f}" for r in rs), "/".join(f"{r['p_gauss_at1']:.3f}" for r in rs),
                     "/".join(fmt(r["dmin_law"]) for r in rs), "/".join(fmt(r["dmin_gauss"]) for r in rs),
                     "/".join(fmt(r["dmin_obs_1"]) for r in rs), "/".join(fmt(r["dmin_obs_20"]) for r in rs),
                     fmt(rs[0]["t_rel"]), fmt(rs[-1]["t_rel"]))
    ok_chk = all(r["within_tolerance"] for r in agg["check"])
    for r in agg["check"]:
        stuck = "".join(f"; {k_[6:-4].replace('_', ' ')} {r[k_]:.4f} (computed {r[k_[:-4] + '_model']:.4f})"
                        for k_ in r if k_.startswith("stuck_") and k_.endswith("_emp"))
        log.info("check %s %s %s t/t0 %s: tails %.5f/%.5f (0.005), %.6f/%.6f (0.0005); most powerful test: "
                 "false-alarm rate %s; power %.4f (computed %.4f)%s: %s", r["case"], r["design"], r["read"],
                 fmt(r["t_rel"]),
                 r["tail_lo_emp"], r["tail_hi_emp"], r["tail_lo2_emp"], r["tail_hi2_emp"],
                 ", ".join(f"{r[f'fpr_np_{al:g}_emp']:.5f} (alpha {al:g})" for al in e10.check_alphas),
                 r["power_np_emp"], r["power_np_model"], stuck,
                 "within tolerance" if r["within_tolerance"] else "OUTSIDE tolerance")
    log.info("G1 row law against sampled rows: every check row within tolerance: %s",
             "yes" if ok_chk else "no (see the check rows)")
    for cn, dn, t in e10.conv_points:
        rs = [r for r in agg["conv"] if (r["case"], r["design"], r["t_rel"]) == (cn, dn, t)]
        log.info("table spacing %s %s t/t0 %s: relative change of the averaged bound with half the spacing %s "
                 "(alpha %s)", cn, dn, fmt(t), "/".join(f"{r['rel_change']:+.4f}" for r in rs),
                 "/".join(f"{r['alpha']:g}" for r in rs))
    ok_conv = all(r["within_tolerance"] for r in agg["conv"])
    log.info("G2 table spacing: every change within %.0f %%: %s", 100 * e10.conv_tol, "yes" if ok_conv else "no")
    h1 = file_hashes(inputs)
    ok_in = h1 == (h0 if prev is None else prev["input_sha256"])
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E10 run %s complete in %.1f s; every number above traces to %s", runstamp,
             time.perf_counter() - t_start, run_dir)
    return 0 if ok_in else 1


if __name__ == "__main__":
    sys.exit(main())
