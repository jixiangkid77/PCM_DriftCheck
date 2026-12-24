#!/usr/bin/env python3
"""E9 check R3: an independent check of one E9 run.

This check is written from the protocol text only: experiments/E9/E9_protocol.md (devices,
arrays, seeds and draw order, read treatments, readouts, rules, variance law, intervals,
contrasts, outputs), experiments/E3.1/E3_1_protocol.md (histogram cells, exceedances at q times
a threshold, the merged-histogram quantile, BCa with the two jackknives, the spread
statistics, the frozen share and its array part, the system-level alarm statistics) and
the parameter values of experiments/E9/E9_config.py (read here from the run's config.json).
It does not import the experiment code or the variance-law module. The device formulas
are implemented below from the protocol; their coefficients are those of the aihwkit 1.2.0
noise-model files kept in third_party/aihwkit_1_2_0_noise/. src/pcm_drift/devices.py is
loaded by file path for one purpose only: to compare it with the implementation here.

Checks (one run directory, full or smoke):
  1  device models against devices.py (relative 1e-12);
  2  variance law: sigma_law, rho and rho_off of every cell, readout and read treatment
     against the records, fpr.csv and sigma.csv (relative 1e-6);
  3  rebuild from the seeds of the calibration ensemble, theta0 and the evaluation arrays
     of the main cell and of the pcmlike cell: theta0, exceedances of every rule, alarmed
     inferences, stored cells and counts above them, calibration histograms (exact), the
     sums of u and u^2 (1e-12 of their own scale);
  4  from the stored records of every cell: bootstrap weights, q*, replicates, both
     jackknives, every BCa and percentile interval of fpr.csv, calibration.csv, spread and
     system-level statistics, sigma.csv, contrasts.csv, main_first_arrays.csv and
     variant_contrasts.csv (floats relative 1e-12, integers exact; 1e-10 where noted);
  5  R2-type: stored cells exact at the band and the constant tolerance, every factor used
     inside the stored cells, ratio scales finite;
  6  R5: the t0 coverage count against the "coverage at t0" line of the run log.

Usage (from the repository root):
  python3 -B experiments/E9/independent/e9_check.py --run results/E9/<runstamp>
         [--log logs/E9/E9_<runstamp>.log] [--n-eval-check N]
Exit status 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import os

# One core per job: the thread counts must be set before numpy loads its BLAS.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402
from scipy.stats import binom  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEVICES_PY = REPO / "src" / "pcm_drift" / "devices.py"

READOUTS = ("direct", "ratio")
MODES = ("per_time", "per_inference", "off")
METRICS = ("fpr", "alarm")
# which stored cells serve a rule and metric (band_off uses the band cells, protocol "Histograms")
CELL_KEY = {("band", "fpr"): "hb", ("band", "alarm"): "mb",
            ("const", "fpr"): "hc", ("const", "alarm"): "mc",
            ("band_off", "fpr"): "hb", ("band_off", "alarm"): "mb"}

TOL = 1e-12          # floats recomputed from the records
TOL_ORDER = 1e-10    # floats whose value is a small difference of large sums (summation order)
TOL_LAW = 1e-6       # variance law
TOL_DEV = 1e-12      # device models


def rules_of(mode):
    return ("band", "const") if mode == "off" else ("band", "const", "band_off")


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
    """Collects the largest deviation of every named check over all cells."""

    def __init__(self):
        self.items = {}

    def _item(self, name, tol, kind):
        if name not in self.items:
            self.items[name] = dict(dev=0.0, tol=tol, kind=kind, n=0, bad=0, where="")
        return self.items[name]

    def _shape(self, it, a, b, where):
        if np.shape(a) != np.shape(b):
            it["bad"] += 1
            it["dev"] = np.inf
            it["where"] = f"{where} shape {np.shape(a)} vs {np.shape(b)}"
            return False
        return True

    def rel(self, name, mine, ref, tol=TOL, where=""):
        it = self._item(name, tol, "rel")
        if not self._shape(it, mine, ref, where):
            return
        d = np.atleast_1d(reldev(mine, ref)).ravel()
        it["n"] += d.size
        if d.size == 0:
            return
        k = int(np.argmax(d))
        bad = int(np.count_nonzero(d > tol))
        it["bad"] += bad
        if d[k] > it["dev"] or (bad and not it["where"]):
            it["dev"] = float(d[k])
            idx = np.unravel_index(k, np.shape(mine)) if np.ndim(mine) else ()
            it["where"] = f"{where} {tuple(int(i) for i in idx)}".strip()

    def scaled(self, name, mine, ref, scale, tol=TOL, where=""):
        """max |mine - ref| / scale (the quantity's own scale)."""
        it = self._item(name, tol, "scaled")
        if not self._shape(it, mine, ref, where):
            return
        d = np.atleast_1d(np.abs(np.asarray(mine, float) - np.asarray(ref, float))).ravel()
        d = np.where(np.isnan(d), np.inf, d) / (scale if scale > 0 else 1.0)
        it["n"] += d.size
        bad = int(np.count_nonzero(d > tol))
        it["bad"] += bad
        if d.size and (d.max() > it["dev"] or (bad and not it["where"])):
            k = int(np.argmax(d))
            it["dev"] = float(d[k])
            idx = np.unravel_index(k, np.shape(mine)) if np.ndim(mine) else ()
            it["where"] = f"{where} {tuple(int(i) for i in idx)}".strip()

    def interval(self, name, cands, ref, tol=TOL, where="", floor=0.0):
        """Best match among admissible BCa bounds (see bca_candidates).

        Deviation |mine - ref| / max(|mine|, |ref|, floor); for a difference of two rates the
        floor is the rates (1e-3 of them when both come from the same stored replicates), so that
        a bound near zero is not judged by the rounding of the rates it is the difference of.
        """
        it = self._item(name, tol, "rel")
        ref = np.asarray(ref, dtype=float)
        best, k_best = np.inf, 0
        for k, cd in enumerate(cands):
            d = reldev(cd, ref)
            if floor > 0:
                with np.errstate(invalid="ignore"):
                    d2 = np.abs(cd - ref) / np.maximum(np.maximum(np.abs(cd), np.abs(ref)), floor)
                d = np.where(np.isfinite(d2), np.minimum(d, d2), d)
            dm = float(np.max(d))
            if dm < best:
                best, k_best = dm, k
        it["n"] += ref.size
        if best > tol:
            it["bad"] += 1
        if best > it["dev"] or (best > tol and not it["where"]):
            it["dev"] = best
            it["where"] = where
        if k_best > 0 and best <= tol:
            nt = self._item("BCa bounds matched with near-ties counted otherwise", None, "count_note")
            nt["n"] += 1
            if not nt["where"]:
                nt["where"] = where

    def exact(self, name, mine, ref, where=""):
        it = self._item(name, 0, "exact")
        if not self._shape(it, mine, ref, where):
            return
        mine = np.asarray(mine)
        ref = np.asarray(ref)
        neq = np.atleast_1d(mine != ref)
        it["n"] += neq.size
        nbad = int(np.count_nonzero(neq))
        if nbad:
            it["bad"] += nbad
            diff = np.abs(np.atleast_1d(mine).astype(float) - np.atleast_1d(ref).astype(float)).ravel()
            diff = np.where(np.isnan(diff), np.inf, diff)
            k = int(np.argmax(diff))
            if diff[k] >= it["dev"]:
                it["dev"] = float(diff[k])
                idx = np.unravel_index(k, np.shape(mine)) if np.ndim(mine) else ()
                it["where"] = f"{where} {tuple(int(i) for i in idx)}".strip()

    def flag(self, name, ok, where=""):
        it = self._item(name, None, "flag")
        it["n"] += 1
        if not ok:
            it["bad"] += 1
            if not it["where"]:
                it["where"] = where

    def note(self, name, text):
        it = self._item(name, None, "note")
        it["where"] = text

    def report(self):
        ok_all = True
        width = max(len(k) for k in self.items) if self.items else 40
        for name, it in self.items.items():
            ok = it["bad"] == 0
            if it["kind"] == "note":
                print(f"{name:<{width}}  {it['where']}")
                continue
            if it["kind"] == "count_note":
                print(f"{name:<{width}}  {it['n']} (first: {it['where']})")
                continue
            ok_all &= ok
            if it["kind"] in ("rel", "scaled"):
                val = f"max dev {it['dev']:.1e} (tol {it['tol']:.0e}, n={it['n']})"
            elif it["kind"] == "exact":
                val = (f"{it['bad']} of {it['n']} differ" +
                       (f", max |diff| {it['dev']:g}" if it["bad"] else ""))
            else:
                val = f"{it['bad']} of {it['n']} fail"
            tail = "" if ok else f"  [worst at {it['where']}]"
            print(f"{name:<{width}}  {val:<44} {'ok' if ok else 'MISMATCH'}{tail}")
        return ok_all


# ----------------------------------------------------------------------------------------
# device models (protocol "Device models"; conductances relative to g_max)
# ----------------------------------------------------------------------------------------
DEVICE_PARAMS = {
    # g_max (uS), t0 (s), t_read (s), programming polynomial in g/g_max (uS at the
    # reference g_max), reference g_max (uS)
    "hermes1": (10.35, 200.0, 512e-9, (0.15781817, 2.32443916, -2.16310839, 0.68841818), 10.35),
    "hermes2": (20.7, 300.0, 512e-9, (0.16603222, 4.71806468, -8.48101252, 4.68961419), 20.7),
    "pcmlike": (25.0, 20.0, 250e-9, (0.26348, 1.9650, -1.1731), 25.0),
}
G_CLIP = 1e-7  # lower clip of |g| in the drift-exponent functions


class Device:
    def __init__(self, name):
        self.name = name
        self.g_max, self.t0, self.t_read, self.prog, self.prog_ref = DEVICE_PARAMS[name]

    def sigma_p(self, g):
        g = np.asarray(g, dtype=float)
        s = self.prog[0] + np.zeros_like(g)
        mat = 1.0
        for coeff in self.prog[1:]:
            mat = mat * g
            s = s + mat * coeff
        # the polynomial gives uS at the reference g_max; scaled to g_max, then relative
        return s * (self.g_max / self.prog_ref) / self.g_max

    def nu_params(self, g):
        g = np.maximum(np.abs(np.asarray(g, dtype=float)), G_CLIP)
        lg = np.log(g)
        if self.name == "pcmlike":
            mu = np.clip(-0.0155 * lg + 0.0244, 0.049, 0.1)
            sd = np.clip(-0.0125 * lg - 0.0059, 0.008, 0.045)
            return mu, sd
        mu = np.where(g < 0.0945, np.clip(-0.0387 * lg - 0.0182, 0.0720, 0.13),
                      -0.0436 * g ** 2 - 0.0126 * g + 0.0736)
        if self.name == "hermes1":
            sd = np.where(g < 0.3039, np.clip(-0.0120 * lg - 0.0023, 0.0124, 0.04),
                          -0.0165 * g ** 2 + 0.0116 * g + 0.0104)
        else:
            sd = np.where(g < 0.3055, np.clip(-0.0117 * lg - 0.0057, 0.0091, 0.04),
                          -0.0118 * g ** 2 + 0.0093 * g + 0.0073)
        return mu, sd

    def q(self, gp):
        g = np.abs(np.asarray(gp, dtype=float))
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.name == "pcmlike":
                return np.minimum(0.0088 / np.maximum(g ** 0.65, 1e-3), 0.2)
            lg = np.log(g)
            if self.name == "hermes1":
                lo = np.clip(-0.0078 * lg + 0.0038, 0.0179, 0.04)
                hi = 0.0664 * g ** 3 - 0.1352 * g ** 2 + 0.0768 * g + 0.0088
                return np.where(g < 0.1591, lo, hi)
            lo = np.clip(-0.0117 * lg - 0.0069, 0.015, 0.04)
            hi = 0.0069 * g ** 3 - 0.0280 * g ** 2 + 0.0211 * g + 0.0123
            return np.where(g < 0.16, lo, hi)

    def F(self, t_rel):
        t = self.t0 * t_rel
        return np.sqrt(np.log((t + self.t_read) / (2.0 * self.t_read)))

    def program(self, g, xi):
        return np.maximum(g + self.sigma_p(g) * xi, 0.0)

    def drift_nu(self, g, zeta):
        mu, sd = self.nu_params(g)
        return np.abs(mu + sd * zeta)

    def drift(self, gp, nu, t_rel):
        return gp * float(t_rel) ** (-nu)

    def read(self, gp, G, t_rel, eta):
        return np.maximum(G + np.abs(G) * self.q(gp) * self.F(t_rel) * eta, 0.0)


def time_grid(dev, horizon):
    k = 0
    while dev.t0 * 10.0 ** k < horizon:
        k += 1
    return 10.0 ** np.arange(k + 1)


def load_devices_module():
    spec = importlib.util.spec_from_file_location("e9chk_devices_under_check", DEVICES_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look the module up while the class is built
    spec.loader.exec_module(mod)
    return mod


def check_devices(chk, horizon):
    mod = load_devices_module()
    rng = np.random.default_rng(np.random.SeedSequence([20261220, 990, 1]))
    branch = (0.0945, 0.3039, 0.3055, 0.1591, 0.16)
    targets = np.concatenate(
        [np.linspace(0.0, 1.0, 201),
         [1e-12, 1e-9, 1e-8, 5e-8, 1e-7, 2e-7, 1e-6, 1e-5, 1e-4, 1e-3, 0.003, 0.01, 0.02, 0.05]]
        + [[b * (1 - 1e-12), b, b * (1 + 1e-12)] for b in branch])
    for name in DEVICE_PARAMS:
        mine, ref = Device(name), mod.MODELS[name]
        g = np.repeat(targets, 64)
        xi, zeta = rng.standard_normal((2, g.size))
        chk.rel("devices: sigma_p, mu_nu, sigma_nu, q, F vs devices.py",
                mine.sigma_p(targets), ref.sigma_prog(targets), TOL_DEV, f"{name} sigma_p")
        for a, b, lab in zip(mine.nu_params(targets), ref.nu_params(targets), ("mu", "sd")):
            chk.rel("devices: sigma_p, mu_nu, sigma_nu, q, F vs devices.py", a, b, TOL_DEV, f"{name} {lab}")
        chk.rel("devices: sigma_p, mu_nu, sigma_nu, q, F vs devices.py",
                mine.q(targets), ref.q_read(targets), TOL_DEV, f"{name} q")
        gp_m, gp_r = mine.program(g, xi), ref.program(g, xi)
        nu_m, nu_r = mine.drift_nu(g, zeta), ref.drift_nu(g, zeta)
        chk.rel("devices: programmed conductance vs devices.py", gp_m, gp_r, TOL_DEV, name)
        chk.rel("devices: drift exponent vs devices.py", nu_m, nu_r, TOL_DEV, name)
        tg = np.concatenate([time_grid(mine, horizon), [2.5, 37.0, 4.2e3]])
        for t in tg:
            chk.rel("devices: sigma_p, mu_nu, sigma_nu, q, F vs devices.py",
                    mine.F(t), ref.read_factor(t), TOL_DEV, f"{name} F t={t:g}")
            eta = rng.standard_normal(g.size)
            G_m, G_r = mine.drift(gp_m, nu_m, t), ref.drifted(gp_r, nu_r, t)
            chk.rel("devices: read conductance vs devices.py",
                    mine.read(gp_m, G_m, t, eta), ref.read(gp_r, G_r, t, eta), TOL_DEV, f"{name} t={t:g}")
            # a pass without programming noise puts g_p exactly on the branch points of q
            chk.rel("devices: read conductance vs devices.py",
                    mine.read(g, mine.drift(g, nu_m, t), t, eta),
                    ref.read(g, ref.drifted(g, nu_r, t), t, eta), TOL_DEV, f"{name} xi=0 t={t:g}")


# ----------------------------------------------------------------------------------------
# variance law (protocol "Variance law")
# ----------------------------------------------------------------------------------------
def gauss_grid(n, half):
    z = np.linspace(-half, half, n)
    w = np.exp(-0.5 * z * z)
    return z, w / w.sum()


class Law:
    def __init__(self, dev, g_min, m, c, cfg, t_rels):
        self.dev, self.t_rels = dev, np.asarray(t_rels, float)
        R = cfg["R"]
        zg, wg = gauss_grid(1601, 8.0)
        ze, we = gauss_grid(1201, 6.0)
        nv = 4001
        vg = np.linspace(-1.0, 1.0, nv)
        g_plus = g_min + (1.0 - g_min) * np.maximum(vg, 0.0)
        g_minus = g_min + (1.0 - g_min) * np.maximum(-vg, 0.0)
        uniq, inv = np.unique(np.concatenate([g_plus, g_minus]), return_inverse=True)
        A1, A2, A2q, B1, B2 = self._device_moments(uniq, zg, wg)

        # Monte Carlo rows of the value part
        rows = cfg["law_rows"]
        rng = np.random.default_rng(np.random.SeedSequence([cfg["law_seed"], m, c]))
        w = np.clip(rng.normal(0.0, cfg["w_sigma"], (rows, m)), -1.0, 1.0)
        U = np.clip((c / m) * w.sum(axis=1), -1.0, 1.0)

        # linear interpolation on vg: the positions do not change with t, so I set them up once
        def setup(x):
            i = np.clip(np.searchsorted(vg, x, side="right") - 1, 0, nv - 2)
            f = (x - vg[i]) / (vg[i + 1] - vg[i])
            return i, f

        iU, fU = setup(U)
        iw, fw = setup(w)
        # sums of interpolated values are linear in the table: weights per table entry
        wtU = (np.bincount(iU, weights=1 - fU, minlength=nv) + np.bincount(iU + 1, weights=fU, minlength=nv))
        wtw = (np.bincount(iw.ravel(), weights=(1 - fw).ravel(), minlength=nv)
               + np.bincount(iw.ravel() + 1, weights=fw.ravel(), minlength=nv))
        cm = c / m
        T = len(self.t_rels)
        self.e_delta2 = {True: np.empty(T), False: np.empty(T)}
        for k, t in enumerate(self.t_rels):
            m1 = A1 * B1[:, k]
            h_all = m1[inv]
            h = h_all[:nv] - h_all[nv:]
            hU = h[iU] + fU * (h[iU + 1] - h[iU])
            hw = (h[iw] + fw * (h[iw + 1] - h[iw])).sum(axis=1)
            value_part = np.mean((hU - cm * hw) ** 2)
            for read in (True, False):
                F2 = float(dev.F(t)) ** 2 if read else 0.0
                var = (A2 + F2 * A2q) * B2[:, k] - m1 * m1
                v_all = var[inv]
                Ve = v_all[:nv] + v_all[nv:]
                device_part = (wtU @ Ve) / rows + cm * cm * (wtw @ Ve) / rows
                self.e_delta2[read][k] = device_part + value_part

        # E[s^2] of the single reference device
        g_ref = cfg["g_ref"]
        gp = np.maximum(g_ref + dev.sigma_p(g_ref) * zg, 0.0)
        qg = dev.q(gp)
        mu, sd = dev.nu_params(g_ref)
        nu = np.abs(mu + sd * zg)
        F0 = float(dev.F(1.0))
        self.es2 = {True: np.ones(T), False: np.ones(T)}
        for k, t in enumerate(self.t_rels):
            if t == 1.0:
                continue  # s(t0) = 1
            e2nu = wg @ np.exp(2.0 * nu * np.log(t))
            Ft = float(dev.F(t))
            inner = (1.0 / (1.0 + qg[:, None] * Ft * ze[None, :]) ** 2) @ we
            self.es2[True][k] = (wg @ ((1.0 + qg * qg * F0 * F0) * inner)) * e2nu
            self.es2[False][k] = e2nu
        self.R = R

    def _device_moments(self, g, zg, wg, chunk=1000):
        dev = self.dev
        n, T = g.size, len(self.t_rels)
        A1, A2, A2q = np.empty(n), np.empty(n), np.empty(n)
        B1, B2 = np.empty((n, T)), np.empty((n, T))
        lt = np.log(self.t_rels)
        for s in range(0, n, chunk):
            gg = g[s:s + chunk]
            gp = np.maximum(gg[:, None] + dev.sigma_p(gg)[:, None] * zg[None, :], 0.0)
            qg = dev.q(gp)
            A1[s:s + chunk] = gp @ wg
            A2[s:s + chunk] = (gp * gp) @ wg
            A2q[s:s + chunk] = (gp * gp * qg * qg) @ wg
            mu, sd = dev.nu_params(gg)
            nu = np.abs(mu[:, None] + sd[:, None] * zg[None, :])
            for k in range(T):
                if self.t_rels[k] == 1.0:
                    B1[s:s + chunk, k] = 1.0  # E[tau^-nu] = 1 at t0
                    B2[s:s + chunk, k] = 1.0
                else:
                    B1[s:s + chunk, k] = np.exp(-nu * lt[k]) @ wg
                    B2[s:s + chunk, k] = np.exp(-2.0 * nu * lt[k]) @ wg
        return A1, A2, A2q, B1, B2

    def sigma(self, readout, read):
        s2 = self.R * self.e_delta2[read] / 3.0
        if readout == "ratio":
            s2 = self.es2[read] * s2
        return np.sqrt(s2)

    def combo(self, readout, mode):
        """(sigma_law, rho, rho_off) of a readout and read treatment."""
        read = mode != "off"  # per_inference uses the law of per_time
        sig = self.sigma(readout, read)
        sig_off = self.sigma(readout, False)
        return sig, sig / sig[0], sig_off / sig_off[0]


# ----------------------------------------------------------------------------------------
# histogram, quantile, rates, intervals (E3.1 protocol "Histograms" ... "Intervals")
# ----------------------------------------------------------------------------------------
def hist_edges(cfg):
    n = cfg["hist_bins"]
    e = np.exp(np.linspace(np.log(cfg["hist_lo"]), np.log(cfg["hist_hi"]), n + 1))
    e[n // 2] = 1.0
    return e, np.log(e)


def hist_cells(thr, x):
    """Cell index of every value: the number of thresholds strictly below it."""
    return np.searchsorted(thr, x, side="left")


def hist_quantile(H, le, level):
    """Quantile factor of (merged) calibration histograms, rows of H (counts per cell)."""
    H = np.asarray(H, dtype=float)
    n = H.sum(axis=-1)
    p = level * (n - 1.0)
    cum = np.cumsum(H, axis=-1)
    i = np.argmax(cum >= (p + 1.0)[..., None], axis=-1)
    if np.any(i < 1) or np.any(i > le.size - 1):
        raise ValueError("calibration quantile outside the histogram edges")
    hi = np.take_along_axis(H, i[..., None], axis=-1)[..., 0]
    below = np.take_along_axis(cum, i[..., None], axis=-1)[..., 0] - hi
    f = (p + 1.0 - below) / hi
    return np.exp(le[i - 1] + f * (le[i] - le[i - 1]))


def exceed_at(cells, above, j_lo, factors, le, weights=None):
    """Exceedance totals at factor * threshold from stored cells j_lo ... j_lo+W-1.

    cells (A, W), above (A,), factors (F,); weights (F, A) of a bootstrap, or None for all
    arrays once. Returns (totals (F,), every factor inside the stored cells).
    """
    cells = np.asarray(cells, dtype=float)
    A, W = cells.shape
    above = np.asarray(above, dtype=float)
    tail = np.empty((A, W + 1))
    tail[:, W] = above
    tail[:, :W] = np.cumsum(cells[:, ::-1], axis=1)[:, ::-1] + above[:, None]
    lnq = np.log(np.asarray(factors, dtype=float))
    j = np.searchsorted(le, lnq, side="left") - 1          # e_j < q <= e_{j+1}
    jj = j + 1 - j_lo                                      # stored index of cell j+1
    inside = (j >= 0) & (j + 1 < le.size) & (jj >= 0) & (jj <= W - 1)
    jc = np.clip(j, 0, le.size - 2)
    jjc = np.clip(jj, 0, W - 1)
    frac = (le[jc + 1] - lnq) / (le[jc + 1] - le[jc])
    t_hi = tail[:, jjc + 1]
    c_in = cells[:, jjc]
    # every term is an integer below 2^53, so these sums are exact in any order
    if weights is None:
        tot = t_hi.sum(axis=0) + frac * c_in.sum(axis=0)
    else:
        w = np.asarray(weights, dtype=float)
        tot = (w * t_hi.T).sum(axis=1) + frac * (w * c_in.T).sum(axis=1)
    tot = np.where(inside, tot, np.nan)
    return tot, bool(inside.all())


NEAR_TIE = 1e-12  # replicates this close to the estimate (relative to the rates) are ties up to rounding


def bca_candidates(est, reps, jacks, level, scale):
    """BCa bounds; first entry from the floating-point comparison of the replicates with the
    estimate, then one entry per other admissible share when some replicates equal the
    estimate only up to rounding (a replicate can equal the estimate exactly in exact
    arithmetic, and then "ties count half" depends on the last bit of two sums)."""
    reps = np.asarray(reps, dtype=float)
    B = reps.size
    if np.isnan(reps).any() or np.isnan(est):
        return [np.array([np.nan, np.nan])]
    num = den = 0.0
    for J in jacks:
        J = np.asarray(J, dtype=float)
        n = J.size
        U = (n - 1) * (J.mean() - J)
        num += np.sum(U ** 3) / n ** 3
        den += np.sum(U ** 2) / n ** 2
    # with no jackknife variation (identical rates) I take a = 0; the bounds are then the
    # common value of the replicates whatever a is
    a = num / (6.0 * den ** 1.5) if den > 0 else 0.0
    alpha = round((1.0 - level) / 2.0, 12)
    z = ndtri(np.array([alpha, 1.0 - alpha]))

    def bounds(count):
        share = min(max(count / B, 1.0 / (2 * B)), 1.0 - 1.0 / (2 * B))
        z0 = ndtri(share)
        return np.quantile(reps, ndtr(z0 + (z0 + z) / (1.0 - a * (z0 + z))))

    count0 = np.count_nonzero(reps < est) + 0.5 * np.count_nonzero(reps == est)
    out = [bounds(count0)]
    near = np.abs(reps - est) <= NEAR_TIE * scale
    n_near = int(np.count_nonzero(near))
    if n_near:
        strict = np.count_nonzero((reps < est) & ~near)
        for j in range(2 * n_near + 1):
            cnt = strict + 0.5 * j
            if cnt != count0:
                out.append(bounds(cnt))
    return out


def pct(reps, level):
    alpha = round((1.0 - level) / 2.0, 12)
    reps = np.asarray(reps, dtype=float)
    if np.isnan(reps).any():
        return np.array([np.nan, np.nan])
    return np.quantile(reps, [alpha, 1.0 - alpha])


def boot_draws(seed, n, B):
    """Counts of n integers drawn per replicate, (B, n)."""
    rows = np.arange(B)[:, None] * n
    return np.bincount((seed + rows).ravel(), minlength=B * n).reshape(B, n)


def boot_weights(cfg, m, c, n_cal, n_eval):
    B = cfg["n_boot"]
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed_base"], cfg["branch_bootstrap"], m, c]))
    dc = rng.integers(0, n_cal, size=(B, n_cal))
    de = rng.integers(0, n_eval, size=(B, n_eval))
    return boot_draws(dc, n_cal, B), boot_draws(de, n_eval, B)


def contrast_weights(cfg, n1):
    B = cfg["n_boot"]
    _, m, c = cfg["main"]
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed_base"], cfg["branch_contrast"], m, c]))
    return boot_draws(rng.integers(0, n1, size=(B, n1)), n1, B)


# ----------------------------------------------------------------------------------------
# rule statistics from the stored records
# ----------------------------------------------------------------------------------------
def rule_stats(rec, pre, rule, metric, qs, qj, w_eval, n_sel, N, K, le):
    """Point estimate, replicates, both jackknives of one rate on the first n_sel arrays."""
    key = CELL_KEY[(rule, metric)]
    cells = rec[f"{pre}_{key}"][:n_sel]
    above = rec[f"{pre}_{key}_above"][:n_sel]
    j_lo = int(rec[f"{pre}_window"][0])
    rho, rof = rec[f"{pre}_rho"], rec[f"{pre}_rho_off_law"]
    if metric == "fpr":
        cnt = rec[f"{pre}_cnt_{rule}"][:n_sel].astype(np.int64).sum(axis=2)
        den = N * K
    else:
        cnt = rec[f"{pre}_any_{rule}"][:n_sel].astype(np.int64)
        den = N
    T = rho.size
    tot = cnt.sum(axis=0)
    est = tot / (n_sel * den)
    jke = (tot[None, :] - cnt) / ((n_sel - 1) * den)
    reps = np.empty((qs.size, T))
    jkc = np.empty((qj.size, T))
    inside = True
    factors = []
    for t in range(T):
        fac = rof[t] / rho[t] if rule == "band_off" else 1.0
        fb, fj = qs * fac, qj * fac
        factors.append(np.concatenate([fb, fj]))
        nb, ok1 = exceed_at(cells[:, t, :], above[:, t], j_lo, fb, le, w_eval)
        nj, ok2 = exceed_at(cells[:, t, :], above[:, t], j_lo, fj, le, None)
        reps[:, t] = nb / (n_sel * den)
        jkc[:, t] = nj / (n_sel * den)
        inside &= ok1 and ok2
    return dict(est=est, reps=reps, jkc=jkc, jke=jke, inside=inside, factors=np.concatenate(factors))


def spread_stats(cnt, anyc, s1, s2, N, K):
    """Spread, system-level and frozen-share statistics of the band at one t (E3.1)."""
    A = cnt.shape[0]
    g = cnt / N
    p = cnt.sum() / (A * N * K)
    arr = cnt.sum(axis=1) / (N * K)
    an = anyc / N
    gm = s1 / N
    wv = s2 / N - gm ** 2
    vg = np.var(gm)
    s_g = np.mean(np.var(gm, axis=1, ddof=1))
    s_a = np.var(gm.mean(axis=1), ddof=1) - s_g / K
    return {
        "group_never": np.mean(cnt == 0), "group_p50": np.median(g),
        "group_p90": np.quantile(g, 0.9), "group_p99": np.quantile(g, 0.99), "group_max": g.max(),
        "group_above_10": np.mean(g > 0.1), "group_above_50": np.mean(g > 0.5),
        "array_p50": np.median(arr), "array_p90": np.quantile(arr, 0.9), "array_max": arr.max(),
        "array_any_p50": np.median(an), "array_any_p90": np.quantile(an, 0.9), "array_any_max": an.max(),
        "array_any_above_50": np.mean(an > 0.5),
        "array_alarm_indep": 1.0 - (1.0 - p) ** K, "array_alarm_union": K * p,
        "frozen_share": vg / (vg + wv.mean()), "frozen_array_part": s_a / (s_a + s_g),
    }


SPREAD_TOL = {"frozen_array_part": TOL_ORDER}


def sigma_sim(s1, s2, N, K):
    """Pooled mean and sd of u (population) and the leave-one-array-out jackknife se."""
    A = s1.shape[0]
    n = A * N * K
    S1, S2 = s1.sum(), s2.sum()
    mean = S1 / n
    sd = np.sqrt(S2 / n - mean ** 2)
    a1, a2 = s1.sum(axis=1), s2.sum(axis=1)
    nn = (A - 1) * N * K
    mj = (S1 - a1) / nn
    sj = np.sqrt((S2 - a2) / nn - mj ** 2)
    se = np.sqrt((A - 1) / A * np.sum((sj - sj.mean()) ** 2))
    return mean, sd, se


# ----------------------------------------------------------------------------------------
# CSV access
# ----------------------------------------------------------------------------------------
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fnum(s):
    return float(s) if s not in ("", None) else np.nan


def tkey(t):
    return f"{float(t):.6g}"


def index_rows(rows, keys):
    out = {}
    for r in rows:
        out[tuple(r[k] if k != "t_rel" else tkey(r[k]) for k in keys)] = r
    return out


def cell_name(variant, m, c):
    return f"{variant}_m{m}_c{c}"


def load_record(run, name):
    with np.load(run / "records" / f"{name}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------------------
# 2 + 4 + 5: law and stored records of one cell
# ----------------------------------------------------------------------------------------
def check_cell(run, cell, cfg, tabs, chk, e, le, is_main):
    _, variant, model, g_min, m, c = cell
    name = cell_name(variant, m, c)
    rec = load_record(run, name)
    dev = Device(model)
    t_rels = time_grid(dev, cfg["horizon_s"])
    N, K = cfg["n_mvm"], cfg["C"] // m
    n_cal = cfg["n_cal"]
    A = cfg["n_eval_main"] if is_main else cfg["n_eval"]
    level = cfg["ci_level"]
    where0 = name
    chk.exact("records: time grid t/t0", rec["t_rel"], t_rels, where0)
    chk.exact("records: array counts (n_cal, n_eval)",
              np.array([rec["w_cal"].shape[1], rec["w_eval"].shape[1]]), np.array([n_cal, A]), where0)
    chk.rel("records: log-spaced edges", rec["log_edges"], le, TOL, where0)
    chk.flag("R2: ratio scales finite", bool(np.isfinite(rec["s_eval"]).all()), name)
    chk.flag("R2: ratio scale at t0 is 1", bool(np.all(rec["s_eval"][:, 0, :] == 1.0)), name)

    # 2: variance law
    law = Law(dev, g_min, m, c, cfg, t_rels)
    fpr_ix, sig_ix, cal_ix = tabs["fpr"], tabs["sigma"], tabs["cal"]
    for ro in READOUTS:
        for mode in MODES:
            pre = f"{ro}_{mode}"
            sig, rho, rof = law.combo(ro, mode)
            w = f"{name} {pre}"
            chk.rel("law: sigma_law vs records", sig, rec[f"{pre}_sigma_model"], TOL_LAW, w)
            chk.rel("law: rho vs records", rho, rec[f"{pre}_rho"], TOL_LAW, w)
            chk.rel("law: rho_off vs records", rof, rec[f"{pre}_rho_off_law"], TOL_LAW, w)
            for k, t in enumerate(t_rels):
                r = fpr_ix.get((variant, str(m), str(c), ro, mode, tkey(t)))
                s = sig_ix.get((variant, str(m), str(c), ro, mode, tkey(t)))
                if r is None or s is None:
                    chk.flag("csv: expected rows present", False, f"{w} t={t:g}")
                    continue
                chk.rel("law: rho vs fpr.csv", rho[k], fnum(r["rho"]), TOL_LAW, f"{w} t={t:g}")
                if mode != "off":
                    chk.rel("law: rho_off vs fpr.csv", rof[k], fnum(r["rho_off_law"]), TOL_LAW, f"{w} t={t:g}")
                chk.rel("law: sigma_law vs sigma.csv", sig[k], fnum(s["sigma_model"]), TOL_LAW, f"{w} t={t:g}")

    # 4: bootstrap weights and quantiles
    wc, we = boot_weights(cfg, m, c, n_cal, A)
    chk.exact("records: bootstrap weights (calibration)", wc, rec["w_cal"], where0)
    chk.exact("records: bootstrap weights (evaluation)", we, rec["w_eval"], where0)
    q = {}
    for mode in MODES:
        hcal = rec[f"direct_{mode}_hcal"]
        chk.exact("records: calibration histograms equal for both readouts",
                  rec[f"ratio_{mode}_hcal"], hcal, f"{name} {mode}")
        chk.exact("records: calibration histogram totals", hcal.sum(axis=1),
                  np.full(n_cal, N * K), f"{name} {mode}")
        qs = hist_quantile(wc.astype(float) @ hcal.astype(float), le, 1.0 - cfg["fpr0"])
        qj = hist_quantile(hcal.sum(axis=0)[None, :].astype(float) - hcal, le, 1.0 - cfg["fpr0"])
        q[mode] = (qs, qj)
        for ro in READOUTS:
            pre = f"{ro}_{mode}"
            chk.rel("records: q* of the replicates", qs, rec[f"{pre}_q_star"], TOL, f"{name} {pre}")
            chk.rel("records: q of the calibration jackknife", qj, rec[f"{pre}_q_jk"], TOL, f"{name} {pre}")

    stats = {}
    for ro in READOUTS:
        for mode in MODES:
            pre = f"{ro}_{mode}"
            w = f"{name} {pre}"
            qs, qj = q[mode]
            theta0 = float(rec[f"{pre}_theta0"])
            rho, rof = rec[f"{pre}_rho"], rec[f"{pre}_rho_off_law"]
            j_lo, j_hi = (int(v) for v in rec[f"{pre}_window"])
            W = j_hi - j_lo + 2
            for key in ("hb", "mb", "hc", "mc"):
                chk.exact("records: stored cells span the window", rec[f"{pre}_{key}"].shape[2], W, f"{w} {key}")
            chk.exact("records: theta0 equal for both readouts", theta0, float(rec[f"direct_{mode}_theta0"]), w)
            # 5: R2-type checks. The exceedances of the band and of the constant tolerance are
            # those of e_{n/2} = 1, i.e. the counts of the cells above cell n/2 (fraction 0)
            idx_one = e.size // 2 + 1 - j_lo
            for rule, hk, mk in (("band", "hb", "mb"), ("const", "hc", "mc")):
                tail_h = rec[f"{pre}_{hk}"][:, :, idx_one:].astype(np.int64).sum(axis=2) + rec[f"{pre}_{hk}_above"]
                tail_m = rec[f"{pre}_{mk}"][:, :, idx_one:].astype(np.int64).sum(axis=2) + rec[f"{pre}_{mk}_above"]
                chk.exact("R2: stored cells give the exceedance counts (band, constant)", tail_h,
                          rec[f"{pre}_cnt_{rule}"].astype(np.int64).sum(axis=2), f"{w} {rule}")
                chk.exact("R2: stored cells give the alarmed inferences (band, constant)", tail_m,
                          rec[f"{pre}_any_{rule}"].astype(np.int64), f"{w} {rule}")
                # the cells below the window are not stored: the stored ones can hold at most all values
                for key, total in ((hk, N * K), (mk, N)):
                    s_tot = rec[f"{pre}_{key}"].astype(np.int64).sum(axis=2) + rec[f"{pre}_{key}_above"]
                    chk.flag("R2: stored cells hold at most N K values (N for the maxima)",
                             bool(np.all(s_tot <= total) and np.all(rec[f"{pre}_{key}"] >= 0)), f"{w} {key}")
            facs = []
            for rule in rules_of(mode):
                for metric in METRICS:
                    st = rule_stats(rec, pre, rule, metric, qs, qj, we, A, N, K, le)
                    stats[(ro, mode, rule, metric)] = st
                    facs.append(st["factors"])
                    chk.flag("R2: every factor used inside the stored cells", st["inside"], f"{w} {rule} {metric}")
                    wk = f"{w} {rule} {metric}"
                    chk.rel("records: bootstrap replicates", st["reps"], rec[f"{pre}_{rule}_{metric}_boot"], TOL, wk)
                    chk.rel("records: calibration jackknife", st["jkc"], rec[f"{pre}_{rule}_{metric}_jk_cal"], TOL, wk)
                    chk.rel("records: evaluation jackknife", st["jke"], rec[f"{pre}_{rule}_{metric}_jk_eval"], TOL, wk)
            facs = np.concatenate(facs)
            lo_f, hi_f = facs.min(), facs.max()
            chk.flag("R2: stored cells cover [0.9, 1.1] and every factor used",
                     bool(e[j_lo - 1] < min(lo_f, cfg["window_lo"]) and max(hi_f, cfg["window_hi"]) <= e[j_hi + 1]), w)

            # calibration.csv
            cr = cal_ix.get((variant, str(m), str(c), ro, mode))
            if cr is None:
                chk.flag("csv: expected rows present", False, f"calibration {w}")
            else:
                chk.exact("calibration.csv: theta0 (= records)", fnum(cr["theta0"]), theta0, w)
                chk.exact("calibration.csv: n_cal, n_eval", np.array([int(cr["n_cal"]), int(cr["n_eval"])]),
                          np.array([n_cal, A]), w)
                chk.rel("calibration.csv: theta0 interval", pct(qs * theta0, level),
                        np.array([fnum(cr["theta0_ci_lo"]), fnum(cr["theta0_ci_hi"])]), TOL, w)
                chk.rel("calibration.csv: range of factors used", np.array([lo_f, hi_f]),
                        np.array([fnum(cr["factor_used_lo"]), fnum(cr["factor_used_hi"])]), TOL, w)
                chk.rel("calibration.csv: range covered by the stored cells", np.array([e[j_lo - 1], e[j_hi + 1]]),
                        np.array([fnum(cr["window_q_lo"]), fnum(cr["window_q_hi"])]), TOL, w)

            # fpr.csv and sigma.csv
            for k, t in enumerate(t_rels):
                wt = f"{w} t={t:g}"
                r = fpr_ix.get((variant, str(m), str(c), ro, mode, tkey(t)))
                s = sig_ix.get((variant, str(m), str(c), ro, mode, tkey(t)))
                if r is None or s is None:
                    continue
                chk.exact("fpr.csv: theta0, rho, rho_off (= records)",
                          np.array([fnum(r["theta0"]), fnum(r["rho"])] +
                                   ([fnum(r["rho_off_law"])] if mode != "off" else [])),
                          np.array([theta0, rho[k]] + ([rof[k]] if mode != "off" else [])), wt)
                chk.exact("fpr.csv: t_s, n_cal, n_eval",
                          np.array([fnum(r["t_s"]), int(r["n_cal"]), int(r["n_eval"])]),
                          np.array([dev.t0 * t, n_cal, A]), wt)
                chk.rel("fpr.csv: band f = theta0 rho", fnum(r["f_band"]), theta0 * rho[k], TOL, wt)
                for rule in ("band", "const", "band_off"):
                    for metric in METRICS:
                        cols = [f"{metric}_{rule}", f"{metric}_{rule}_lo", f"{metric}_{rule}_hi"]
                        got = np.array([fnum(r[cc]) for cc in cols])
                        if rule not in rules_of(mode):
                            chk.flag("fpr.csv: band_off columns empty for read noise off",
                                     bool(np.isnan(got).all()), wt)
                            continue
                        st = stats[(ro, mode, rule, metric)]
                        chk.rel("fpr.csv: point estimates", st["est"][k], got[0], TOL, f"{wt} {rule} {metric}")
                        sc = max(abs(st["est"][k]), float(np.max(np.abs(st["reps"][:, k]))))
                        cands = bca_candidates(st["est"][k], st["reps"][:, k],
                                               [st["jkc"][:, k], st["jke"][:, k]], level, sc)
                        chk.interval("fpr.csv: BCa intervals", cands, got[1:], TOL, f"{wt} {rule} {metric}")
                        # the same from the stored replicates and jackknives (checked above), with
                        # exact ties: this tests the interval code of the run on its own inputs
                        base = f"{pre}_{rule}_{metric}"
                        lohi_s = bca_candidates(st["est"][k], rec[f"{base}_boot"][:, k],
                                                [rec[f"{base}_jk_cal"][:, k], rec[f"{base}_jk_eval"][:, k]],
                                                level, 0.0)[0]
                        chk.rel("fpr.csv: BCa intervals from the stored replicates", lohi_s, got[1:], TOL,
                                f"{wt} {rule} {metric}")
                st = stats[(ro, mode, "band", "fpr")]
                chk.rel("fpr.csv: percentile interval of the band rate", pct(st["reps"][:, k], level),
                        np.array([fnum(r["fpr_band_pct_lo"]), fnum(r["fpr_band_pct_hi"])]), TOL, wt)
                sp = spread_stats(rec[f"{pre}_cnt_band"][:, k, :].astype(np.int64), rec[f"{pre}_any_band"][:, k],
                                  rec[f"{pre}_s1"][:, k, :], rec[f"{pre}_s2"][:, k, :], N, K)
                for key, val in sp.items():
                    lab = ("fpr.csv: system-level alarm statistics" if key.startswith("array_alarm")
                           else "fpr.csv: frozen share and array part" if key.startswith("frozen")
                           else "fpr.csv: group and array spread")
                    if key == "frozen_array_part":
                        lab = "fpr.csv: frozen array part (1e-10)"
                    chk.rel(lab, val, fnum(r[key]), SPREAD_TOL.get(key, TOL), f"{wt} {key}")
                mean, sd, se = sigma_sim(rec[f"{pre}_s1"][:, k, :], rec[f"{pre}_s2"][:, k, :], N, K)
                chk.rel("sigma.csv: sigma_sim", sd, fnum(s["sigma_sim"]), TOL, wt)
                chk.rel("sigma.csv: sigma_sim_se, mean_sim (1e-10)", np.array([se, mean]),
                        np.array([fnum(s["sigma_sim_se"]), fnum(s["mean_sim"])]), TOL_ORDER, wt)
                chk.exact("sigma.csv: sigma_model (= records)", fnum(s["sigma_model"]),
                          rec[f"{pre}_sigma_model"][k], wt)
                rel_err = fnum(s["sigma_model"]) / sd - 1.0
                # rel_err is a ratio minus 1: its rounding is that of the ratio, so absolute
                chk.scaled("sigma.csv: rel_err (absolute)", rel_err, fnum(s["rel_err"]), 1.0, TOL, wt)
                chk.flag("sigma.csv: LAW flag", s["flag"] == ("LAW" if abs(rel_err) > cfg["law_tol_rel"] else ""), wt)

    # contrasts.csv
    con_ix = tabs["con"]
    for cname, (ra, ma, rua), (rb, mb_, rub) in contrast_specs():
        for metric in METRICS:
            sa, sb = stats[(ra, ma, rua, metric)], stats[(rb, mb_, rub, metric)]
            for k, t in enumerate(t_rels):
                wt = f"{name} {cname} {metric} t={t:g}"
                r = con_ix.pop((variant, str(m), str(c), cname, metric, tkey(t)), None)
                if r is None:
                    chk.flag("csv: expected rows present", False, f"contrasts {wt}")
                    continue
                est = sa["est"][k] - sb["est"][k]
                rs = max(abs(sa["est"][k]), abs(sb["est"][k]), float(np.max(np.abs(sa["reps"][:, k]))),
                         float(np.max(np.abs(sb["reps"][:, k]))))
                cands = bca_candidates(est, sa["reps"][:, k] - sb["reps"][:, k],
                                       [sa["jkc"][:, k] - sb["jkc"][:, k], sa["jke"][:, k] - sb["jke"][:, k]],
                                       level, rs)
                chk.rel("contrasts.csv: a, b, diff", np.array([sa["est"][k], sb["est"][k], est]),
                        np.array([fnum(r["a"]), fnum(r["b"]), fnum(r["diff"])]), TOL, wt)
                chk.interval("contrasts.csv: BCa interval of the difference", cands,
                             np.array([fnum(r["diff_lo"]), fnum(r["diff_hi"])]), TOL, wt, rs)
                ba, bb = f"{ra}_{ma}_{rua}_{metric}", f"{rb}_{mb_}_{rub}_{metric}"
                lohi_s = bca_candidates(est, rec[f"{ba}_boot"][:, k] - rec[f"{bb}_boot"][:, k],
                                        [rec[f"{ba}_jk_cal"][:, k] - rec[f"{bb}_jk_cal"][:, k],
                                         rec[f"{ba}_jk_eval"][:, k] - rec[f"{bb}_jk_eval"][:, k]], level, 0.0)[0]
                chk.interval("contrasts.csv: BCa interval from the stored replicates", [lohi_s],
                             np.array([fnum(r["diff_lo"]), fnum(r["diff_hi"])]), TOL, wt, 1e-3 * rs)
    out = None
    if is_main or variant in [v[0] for v in tabs["variants"]]:
        out = dict(rec=rec, q=q, wc=wc, t_rels=t_rels, N=N, K=K)
    return out


def contrast_specs():
    specs = []
    for mode in MODES:
        specs.append((f"ratio-direct|{mode}", ("ratio", mode, "band"), ("direct", mode, "band")))
    for ro in READOUTS:
        specs.append((f"per_inference-per_time|{ro}", (ro, "per_inference", "band"), (ro, "per_time", "band")))
        specs.append((f"off-per_time|{ro}", (ro, "off", "band"), (ro, "per_time", "band")))
    for ro in READOUTS:
        for mode in ("per_time", "per_inference"):
            specs.append((f"band_off-band|{ro}|{mode}", (ro, mode, "band_off"), (ro, mode, "band")))
    for ro in READOUTS:
        specs.append((f"const-band|{ro}|per_time", (ro, "per_time", "const"), (ro, "per_time", "band")))
    return specs


# ----------------------------------------------------------------------------------------
# main cell on its first arrays and the variant contrasts
# ----------------------------------------------------------------------------------------
def check_first_arrays(main, variants, cfg, tabs, chk, le):
    n1 = cfg["n_eval"]
    level = cfg["ci_level"]
    w52 = contrast_weights(cfg, n1)
    mf_ix, vc_ix = tabs["mf"], tabs["vc"]
    mvar, mm, mc = cfg["main"]
    N, K = main["N"], main["K"]

    def stats_of(cellrec):
        out = {}
        for ro in READOUTS:
            for mode in MODES:
                qs, qj = cellrec["q"][mode]
                for rule in ("band", "const"):
                    for metric in METRICS:
                        out[(ro, mode, rule, metric)] = rule_stats(
                            cellrec["rec"], f"{ro}_{mode}", rule, metric, qs, qj, w52, n1, N, K, le)
        return out

    ms = stats_of(main)
    rec = main["rec"]
    for ro in READOUTS:
        for mode in MODES:
            pre = f"{ro}_{mode}"
            for k, t in enumerate(main["t_rels"]):
                wt = f"main first {n1} {pre} t={t:g}"
                r = mf_ix.get((mvar, str(mm), str(mc), ro, mode, tkey(t)))
                if r is None:
                    chk.flag("csv: expected rows present", False, f"main_first_arrays {wt}")
                    continue
                chk.exact("main_first_arrays.csv: n_eval", int(r["n_eval"]), n1, wt)
                for rule in ("band", "const"):
                    for metric in METRICS:
                        st = ms[(ro, mode, rule, metric)]
                        got = np.array([fnum(r[f"{metric}_{rule}{s}"]) for s in ("", "_lo", "_hi")])
                        chk.rel("main_first_arrays.csv: rates", st["est"][k], got[0], TOL, f"{wt} {rule} {metric}")
                        sc = max(abs(st["est"][k]), float(np.max(np.abs(st["reps"][:, k]))))
                        cands = bca_candidates(st["est"][k], st["reps"][:, k],
                                               [st["jkc"][:, k], st["jke"][:, k]], level, sc)
                        chk.interval("main_first_arrays.csv: BCa intervals", cands, got[1:], TOL,
                                     f"{wt} {rule} {metric}")
                sp = spread_stats(rec[f"{pre}_cnt_band"][:n1, k, :].astype(np.int64), rec[f"{pre}_any_band"][:n1, k],
                                  rec[f"{pre}_s1"][:n1, k, :], rec[f"{pre}_s2"][:n1, k, :], N, K)
                for key, val in sp.items():
                    lab = ("main_first_arrays.csv: frozen array part (1e-10)" if key == "frozen_array_part"
                           else "main_first_arrays.csv: spread, system-level, frozen share")
                    chk.rel(lab, val, fnum(r[key]), SPREAD_TOL.get(key, TOL), f"{wt} {key}")

    t_main = list(main["t_rels"])
    for vname, vrec in variants:
        vs = stats_of(vrec)
        tv = list(vrec["t_rels"])
        for ro in READOUTS:
            for mode in MODES:
                for rule in ("band", "const"):
                    for metric in METRICS:
                        sa, sb = vs[(ro, mode, rule, metric)], ms[(ro, mode, rule, metric)]
                        for kb, t in enumerate(t_main):
                            ka = tv.index(t)
                            wt = f"{vname} {ro}_{mode} {rule} {metric} t={t:g}"
                            r = vc_ix.pop((vname, mvar, str(mm), str(mc), ro, mode, rule, metric, tkey(t)), None)
                            if r is None:
                                chk.flag("csv: expected rows present", False, f"variant_contrasts {wt}")
                                continue
                            est = sa["est"][ka] - sb["est"][kb]
                            rs = max(abs(sa["est"][ka]), abs(sb["est"][kb]),
                                     float(np.max(np.abs(sa["reps"][:, ka]))), float(np.max(np.abs(sb["reps"][:, kb]))))
                            cands = bca_candidates(est, sa["reps"][:, ka] - sb["reps"][:, kb],
                                                   [sa["jkc"][:, ka] - sb["jkc"][:, kb],
                                                    sa["jke"][:, ka] - sb["jke"][:, kb]], level, rs)
                            chk.exact("variant_contrasts.csv: n_eval", int(r["n_eval"]), n1, wt)
                            chk.rel("variant_contrasts.csv: a, b, diff",
                                    np.array([sa["est"][ka], sb["est"][kb], est]),
                                    np.array([fnum(r["a"]), fnum(r["b"]), fnum(r["diff"])]), TOL, wt)
                            chk.interval("variant_contrasts.csv: BCa interval of the difference", cands,
                                         np.array([fnum(r["diff_lo"]), fnum(r["diff_hi"])]), TOL, wt, rs)


# ----------------------------------------------------------------------------------------
# 3: rebuild from the seeds
# ----------------------------------------------------------------------------------------
class ArrayBuild:
    """One array of a cell, its draws in the order of the protocol ("Seeds")."""

    def __init__(self, dev, g_min, m, c, cfg, branch, a, t_rels):
        R, C, N = cfg["R"], cfg["C"], cfg["n_mvm"]
        K = C // m
        self.dev, self.m, self.c, self.C, self.R, self.K = dev, m, c, C, R, K
        self.t_rels = t_rels
        ss = np.random.SeedSequence([cfg["seed_base"], branch, m, c, a])
        g_dev, self.g_read, self.g_inf, g_in = (np.random.default_rng(s) for s in ss.spawn(4))
        Wl = np.clip(g_dev.normal(0.0, cfg["w_sigma"], (R, C)), -1.0, 1.0)
        U = np.clip((c / m) * Wl.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
        V = np.concatenate([Wl, U], axis=1)
        t_plus = g_min + (1.0 - g_min) * np.maximum(V, 0.0)
        t_minus = g_min + (1.0 - g_min) * np.maximum(-V, 0.0)
        xi_p = g_dev.standard_normal((R, C + K))
        xi_m = g_dev.standard_normal((R, C + K))
        ze_p = g_dev.standard_normal((R, C + K))
        ze_m = g_dev.standard_normal((R, C + K))
        xi_r = g_dev.standard_normal()
        ze_r = g_dev.standard_normal()
        self.X = g_in.random((N, R))
        self.X2 = self.X ** 2
        self.gp_p, self.gp_m = dev.program(t_plus, xi_p), dev.program(t_minus, xi_m)
        self.nu_p, self.nu_m = dev.drift_nu(t_plus, ze_p), dev.drift_nu(t_minus, ze_m)
        self.q_p, self.q_m = dev.q(self.gp_p), dev.q(self.gp_m)
        g_ref = cfg["g_ref"]
        self.gp_ref = dev.program(np.float64(g_ref), xi_r)
        self.nu_ref = dev.drift_nu(np.float64(g_ref), ze_r)
        self.k = 0
        self.ref0 = None

    def defect(self, L):
        R, K, m, C = self.R, self.K, self.m, self.C
        return L[:, C:] - (self.c / m) * L[:, :C].reshape(R, K, m).sum(axis=2)

    def step(self):
        """Next time point: residuals r of the three read treatments, s (read) and s (off)."""
        dev, t = self.dev, self.t_rels[self.k]
        R, C, K = self.R, self.C, self.K
        eta_p = self.g_read.standard_normal((R, C + K))
        eta_m = self.g_read.standard_normal((R, C + K))
        eta_r = self.g_read.standard_normal()
        z = self.g_inf.standard_normal((self.X.shape[0], K))
        G_p, G_m = dev.drift(self.gp_p, self.nu_p, t), dev.drift(self.gp_m, self.nu_m, t)
        L = dev.read(self.gp_p, G_p, t, eta_p) - dev.read(self.gp_m, G_m, t, eta_m)
        r_pt = self.X @ self.defect(L)
        D0 = self.defect(G_p - G_m)
        r_off = self.X @ D0
        F = dev.F(t)
        vr = (np.abs(G_p) * self.q_p * F) ** 2 + (np.abs(G_m) * self.q_m * F) ** 2
        Vd = vr[:, C:] + (self.c / self.m) ** 2 * vr[:, :C].reshape(R, K, self.m).sum(axis=2)
        r_pi = r_off + np.sqrt(self.X2 @ Vd) * z
        G_ref = dev.drift(self.gp_ref, self.nu_ref, t)
        read_ref = dev.read(self.gp_ref, G_ref, t, eta_r)
        if self.k == 0:
            self.ref0 = (read_ref, G_ref)
        s_read = self.ref0[0] / read_ref
        s_off = self.ref0[1] / G_ref
        self.k += 1
        return {"per_time": r_pt, "per_inference": r_pi, "off": r_off}, float(s_read), float(s_off)


def rebuild_cell(cell, cfg, rec, chk, e, n_check, is_main, fpr_ix):
    _, variant, model, g_min, m, c = cell
    name = cell_name(variant, m, c)
    dev = Device(model)
    t_rels = time_grid(dev, cfg["horizon_s"])
    N, K, n_cal = cfg["n_mvm"], cfg["C"] // m, cfg["n_cal"]
    A = cfg["n_eval_main"] if is_main else cfg["n_eval"]
    n_check = A if n_check is None else min(n_check, A)
    t_start = time.time()

    # calibration ensemble: |r| at t0, pooled
    absr = {mode: np.empty((n_cal, N * K)) for mode in MODES}
    for a in range(n_cal):
        arr = ArrayBuild(dev, g_min, m, c, cfg, cfg["branch_cal"], a, t_rels)
        res, _, _ = arr.step()
        for mode in MODES:
            absr[mode][a] = np.abs(res[mode]).ravel()
    theta_used = {}
    for mode in MODES:
        th_mine = np.quantile(absr[mode], 1.0 - cfg["fpr0"])
        for ro in READOUTS:
            th_rec = float(rec[f"{ro}_{mode}_theta0"])
            chk.exact("rebuild: theta0", th_mine, th_rec, f"{name} {ro}_{mode}")
        # the stored theta0 sets the thresholds below, so that a difference in theta0 (if any)
        # shows above and is not repeated in every count
        th = float(rec[f"direct_{mode}_theta0"])
        theta_used[mode] = th
        thr = th * e
        hc = np.stack([np.bincount(hist_cells(thr, absr[mode][a]), minlength=e.size + 1) for a in range(n_cal)])
        for ro in READOUTS:
            chk.exact("rebuild: calibration histograms", hc, rec[f"{ro}_{mode}_hcal"], f"{name} {ro}_{mode}")
    del absr
    t_cal = time.time() - t_start

    # evaluation arrays
    pres = [(ro, mode) for ro in READOUTS for mode in MODES]
    win = {f"{ro}_{mode}": tuple(int(v) for v in rec[f"{ro}_{mode}_window"]) for ro, mode in pres}
    scale = {}
    for ro, mode in pres:
        pre = f"{ro}_{mode}"
        for sk in ("s1", "s2"):
            scale[(pre, sk)] = float(np.max(np.abs(rec[f"{pre}_{sk}"])))
    mine = {}
    for ro, mode in pres:
        pre = f"{ro}_{mode}"
        for key in ("cnt_band", "cnt_const", "cnt_band_off", "any_band", "any_const", "any_band_off",
                    "hb", "mb", "hc", "mc", "hb_above", "mb_above", "hc_above", "mc_above", "s1", "s2"):
            if key.endswith("band_off") and mode == "off":
                continue
            mine[(pre, key)] = np.zeros_like(rec[f"{pre}_{key}"][:n_check])
    s_mine = np.zeros((n_check, t_rels.size, 2))
    t_ev = time.time()
    for a in range(n_check):
        arr = ArrayBuild(dev, g_min, m, c, cfg, cfg["branch_eval"], a, t_rels)
        for k in range(t_rels.size):
            res, s_read, s_off = arr.step()
            s_mine[a, k] = (s_read, s_off)
            for ro, mode in pres:
                pre = f"{ro}_{mode}"
                th = theta_used[mode]
                rho = rec[f"{pre}_rho"][k]
                rof = rec[f"{pre}_rho_off_law"][k]
                if ro == "direct":
                    u = res[mode]
                else:
                    u = (s_off if mode == "off" else s_read) * res[mode]
                x = np.abs(u)
                xm = x.max(axis=1)
                thr = {"band": th * rho, "const": th, "band_off": th * rof}
                for rule in rules_of(mode):
                    mine[(pre, f"cnt_{rule}")][a, k] = np.count_nonzero(x > thr[rule], axis=0)
                    mine[(pre, f"any_{rule}")][a, k] = np.count_nonzero(xm > thr[rule])
                j_lo, j_hi = win[pre]
                for hk, mk, base in (("hb", "mb", th * rho), ("hc", "mc", th)):
                    tj = base * e
                    for key, vals in ((hk, x.ravel()), (mk, xm)):
                        full = np.bincount(hist_cells(tj, vals), minlength=e.size + 1)
                        mine[(pre, key)][a, k] = full[j_lo:j_hi + 2]
                        mine[(pre, f"{key}_above")][a, k] = full[j_hi + 2:].sum()
                mine[(pre, "s1")][a, k] = u.sum(axis=0)
                mine[(pre, "s2")][a, k] = (u * u).sum(axis=0)
    t_ev = time.time() - t_ev
    for (pre, key), val in mine.items():
        ref = rec[f"{pre}_{key}"][:n_check]
        w = f"{name} {pre} {key}"
        if key in ("s1", "s2"):
            chk.scaled("rebuild: sums of u and u^2 (own scale)", val, ref, scale[(pre, key)], TOL, w)
        elif key.startswith("cnt_"):
            chk.exact("rebuild: exceedance counts (band, const, band_off)", val, ref, w)
        elif key.startswith("any_"):
            chk.exact("rebuild: alarmed inferences (band, const, band_off)", val, ref, w)
        else:
            chk.exact("rebuild: stored cells and counts above them", val, ref, w)
    chk.rel("rebuild: ratio scales (read, off)", s_mine, rec["s_eval"][:n_check], TOL, name)
    if n_check == A:
        # with every array rebuilt, the rates of fpr.csv follow from the rebuilt counts
        for ro, mode in pres:
            pre = f"{ro}_{mode}"
            for k, t in enumerate(t_rels):
                r = fpr_ix.get((variant, str(m), str(c), ro, mode, tkey(t)))
                if r is None:
                    continue
                for rule in rules_of(mode):
                    got = np.array([fnum(r[f"fpr_{rule}"]), fnum(r[f"alarm_{rule}"])])
                    val = np.array([mine[(pre, f"cnt_{rule}")][:, k, :].astype(np.int64).sum() / (A * N * K),
                                    mine[(pre, f"any_{rule}")][:, k].astype(np.int64).sum() / (A * N)])
                    chk.rel("rebuild: rates from the rebuilt counts vs fpr.csv", val, got, TOL,
                            f"{name} {pre} {rule} t={t:g}")
    return n_check, A, t_cal, t_ev


# ----------------------------------------------------------------------------------------
# 6: R5
# ----------------------------------------------------------------------------------------
R5_RE = re.compile(r"coverage at t0 \(target exactly ([0-9.]+)\): (\d+) of (\d+) intervals above it "
                   r"\(P\(X >= (\d+)\) = ([0-9.]+)\), (\d+) below it \(P = ([0-9.]+)\), "
                   r"([0-9.]+) expected on each side")


def check_r5(chk, fpr_rows, cfg, log_path):
    fpr0 = cfg["fpr0"]
    side = round((1.0 - cfg["ci_level"]) / 2.0, 12)
    rows = [r for r in fpr_rows if r["readout"] == "ratio" and float(r["t_rel"]) == 1.0]
    n = len(rows)
    above = sum(fnum(r["fpr_band_lo"]) > fpr0 for r in rows)
    below = sum(fnum(r["fpr_band_hi"]) < fpr0 for r in rows)
    pa = float(binom.sf(above - 1, n, side))
    pb = float(binom.sf(below - 1, n, side))
    mine = (f"coverage at t0 (target exactly {fpr0:.3f}): {above} of {n} intervals above it "
            f"(P(X >= {above}) = {pa:.3f}), {below} below it (P = {pb:.3f}), {n * side:.1f} expected on each side")
    chk.note("R5 recount", mine)
    if log_path is None or not Path(log_path).is_file():
        chk.flag("R5: coverage at t0 vs run log", False, f"log not found: {log_path}")
        return
    lines = [ln for ln in Path(log_path).read_text(encoding="utf-8").splitlines() if "coverage at t0" in ln]
    if len(lines) != 1:
        chk.flag("R5: coverage at t0 vs run log", False, f"{len(lines)} coverage lines in the log")
        return
    mt = R5_RE.search(lines[0])
    mm = R5_RE.search(mine)
    if mt is None:
        chk.flag("R5: coverage at t0 vs run log", False, "log line not in the expected form")
        return
    g_log, g_me = mt.groups(), mm.groups()
    ints = (1, 2, 3, 5)
    ok = all(int(g_log[i]) == int(g_me[i]) for i in ints)
    ok &= all(abs(float(g_log[i]) - float(g_me[i])) < 1e-9 for i in (0, 4, 6, 7))
    chk.flag("R5: coverage at t0 vs run log", ok, f"log: {lines[0].split('INFO ')[-1]}")


# ----------------------------------------------------------------------------------------
def find_log(run, stamp):
    out_root = run.resolve().parent
    root = out_root.parent.parent if out_root.parent.name.lower() == "results" else out_root.parent
    return root / "logs" / "E9" / f"E9_{stamp}.log"


def main(argv=None):
    ap = argparse.ArgumentParser(description="E9 R3 independent check of one run directory.")
    ap.add_argument("--run", required=True, help="run directory, e.g. results/E9/<runstamp>")
    ap.add_argument("--log", default=None, help="run log (default: logs/E9/E9_<runstamp>.log next to results/)")
    ap.add_argument("--n-eval-check", type=int, default=None,
                    help="number of evaluation arrays rebuilt per rebuilt cell (default: all)")
    args = ap.parse_args(argv)
    t0 = time.time()
    run = Path(args.run)
    cj = json.loads((run / "config.json").read_text(encoding="utf-8"))
    cfg = cj["config"]
    cells = [tuple(cl) for cl in cj["cells"]]
    stamp = cj.get("runstamp", run.name)
    log_path = Path(args.log) if args.log else find_log(run, stamp)
    e, le = hist_edges(cfg)
    chk = Checker()
    print(f"# E9 R3 independent check of {run} ({len(cells)} cells, smoke={cj.get('plan', {}).get('smoke')})")

    # 1
    ts = time.time()
    check_devices(chk, cfg["horizon_s"])
    print(f"# device models compared ({time.time() - ts:.1f} s)")

    fpr_rows = read_csv(run / "fpr.csv")
    tabs = {
        "fpr": index_rows(fpr_rows, ("variant", "m", "c", "readout", "read_noise", "t_rel")),
        "sigma": index_rows(read_csv(run / "sigma.csv"), ("variant", "m", "c", "readout", "read_noise", "t_rel")),
        "cal": index_rows(read_csv(run / "calibration.csv"), ("variant", "m", "c", "readout", "read_noise")),
        "con": index_rows(read_csv(run / "contrasts.csv"), ("variant", "m", "c", "contrast", "metric", "t_rel")),
        "mf": index_rows(read_csv(run / "main_first_arrays.csv"), ("variant", "m", "c", "readout", "read_noise", "t_rel")),
        "vc": index_rows(read_csv(run / "variant_contrasts.csv"),
                         ("variant", "reference", "m", "c", "readout", "read_noise", "rule", "metric", "t_rel")),
    }
    mvar, mm, mc = cfg["main"]
    tabs["variants"] = [(cl[1],) for cl in cells if cl[4] == mm and cl[5] == mc and cl[1] != mvar]
    n_rows_expected = sum((time_grid(Device(cl[2]), cfg["horizon_s"]).size) * 6 for cl in cells)
    chk.exact("csv: fpr.csv and sigma.csv row counts", np.array([len(tabs["fpr"]), len(tabs["sigma"])]),
              np.array([n_rows_expected, n_rows_expected]))
    chk.exact("csv: calibration.csv row count", len(tabs["cal"]), 6 * len(cells))

    # 2, 4, 5
    keep = {}
    for cl in cells:
        ts = time.time()
        is_main = (cl[1] == mvar and cl[4] == mm and cl[5] == mc)
        out = check_cell(run, cl, cfg, tabs, chk, e, le, is_main)
        if out is not None:
            keep[cl[1] if not is_main else "__main__"] = out
        print(f"# cell {cell_name(cl[1], cl[4], cl[5])}: law and records checked ({time.time() - ts:.1f} s)")
    chk.exact("csv: contrasts.csv rows not matched", len(tabs["con"]), 0)
    ts = time.time()
    if "__main__" in keep:
        variants = [(v[0], keep[v[0]]) for v in tabs["variants"] if v[0] in keep]
        check_first_arrays(keep["__main__"], variants, cfg, tabs, chk, le)
        chk.exact("csv: variant_contrasts.csv rows not matched", len(tabs["vc"]), 0)
        chk.exact("csv: main_first_arrays.csv row count", len(tabs["mf"]),
                  keep["__main__"]["t_rels"].size * 6)
    print(f"# first arrays of the main cell and variant contrasts checked ({time.time() - ts:.1f} s)")

    # 3
    for cl in cells:
        is_main = (cl[1] == mvar and cl[4] == mm and cl[5] == mc)
        if not (is_main or cl[1] == "pcmlike"):
            continue
        ts = time.time()
        rec = keep["__main__"]["rec"] if is_main else (keep.get(cl[1], {}).get("rec")
                                                       or load_record(run, cell_name(cl[1], cl[4], cl[5])))
        n_chk, A, t_cal, t_ev = rebuild_cell(cl, cfg, rec, chk, e, args.n_eval_check, is_main, tabs["fpr"])
        print(f"# rebuilt {cell_name(cl[1], cl[4], cl[5])}: {cfg['n_cal']} calibration arrays ({t_cal:.1f} s), "
              f"{n_chk} of {A} evaluation arrays ({t_ev:.1f} s, {t_ev / max(n_chk, 1):.3f} s per array)")
    keep.clear()

    # 6
    check_r5(chk, fpr_rows, cfg, log_path)

    print("#")
    ok = chk.report()
    print(f"# {time.time() - t0:.1f} s")
    print(f"R3 independent check: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
