#!/usr/bin/env python3
"""E3.2 check R3: an independent check of one E3.2 run.

Written from experiments/E3.2/E3_2_protocol.md, the plan (experiments/E3.2/E3_2_config.py,
experiments/E3.1/E3_1_config.py and the run's config.json) and the modules the protocol names: the
arrays of experiments/E3.1/E3_1_backtest_scale.py (build_array with the E3.1 seed branches) and its
histogram, quantile, interval, spread and binomial helpers, physics_params of
experiments/E3/E3_validity_domain_scan.py, window_top of experiments/E9/E9_measured_statistics.py,
and the library (encodings, checksum, model, drift_model). The E3.2 experiment code is neither
read nor imported.

Checks (one run directory, full or smoke; every size is read from the run's plan):
  1  plan and files: the plan of config.json against E3_2_config / E3_1_config and the
     constants of the protocol (a smoke run lists its reduced sizes as a note); every output
     present; the hashed inputs of the run equal the files used here; partial/<configuration>
     .json rows equal to the CSV rows; the row set of every CSV;
  2  laws, recomputed from the protocol for every configuration: rho of every rule and t
     (model.r_moments direct and ratio, sigma_K from E[s_K], E[s_K^2] of the reference-cell
     Monte Carlo, the probe law, sqrt(E[s_1^2]) of model.ref_scale_moments), the Monte Carlo
     itself (seed and draw order of the protocol: E[s_K^2] and its standard error), the
     mixture factors c(t) (exact empirical G0 where the calibration ensemble is rebuilt; for
     every configuration a bracket of c(t) from the stored calibration histograms), against
     the records, fpr.csv and laws.csv (sigma_law, sigma_sim, its jackknife standard error,
     mean_sim, rel_err, flag, es2 columns, mix columns);
  3  statistics rebuilt from the seeds for the configurations of R3_CONFS present in the run
     (sigma_nu, m, c = 0.04, 16, 1; 0.02, 16, 1; 0.04, 8, 3; or --confs): every calibration
     array at t0 (theta of both classes, numpy quantile,
     linear; the calibration histograms; the pooled G0 of c(t)), the first --n-eval
     evaluation arrays at every t (exceedances per group, alarmed inferences, sums s1 and s2,
     stored cells hb and mb with the counts above them, for every rule), and the ratio scales
     s_K of every evaluation array;
  4  from the records of every configuration: the bootstrap weights (regenerated), q* and the
     calibration jackknife from the stored histograms, the stored-cell window, every replicate
     and jackknife value from the stored cells, the cells exact at every rule's threshold
     (R2 type), the point estimates, the BCa and percentile intervals and the spread columns of
     every row of fpr.csv, every row of contrasts.csv (difference, BCa interval, p_bca),
     calibration.csv, primary.csv (p_bca, Holm, bounds over t, budget flags); the t0 coverage count,
     the budget lists and the law-check summary against the run log, where the log is found;
  5  R0 type: band_ratio against the counts files of an E3.1 run with the same calibration
     ensemble, inferences and time grid (results/E3.1/20261220_0404 for a full run), where
     such files exist.

Readings of the protocol where it leaves a choice (stated so that a mismatch can be traced):
  - the stored cells of a rule are cells of |u| at theta b(t) times the log-spaced edges of
    E3.1 (theta of the class), so every rate of every rule uses the stored cells at factor q;
    the window of a class is the E3.1 / E9 rule applied to the factors q* and q_jk;
  - s_1 of an array is E3's scale (encodings._ratio_scale); s_K for K >= 2 is the ratio of the
    cumulative sums over the cells in the protocol's order; in the Monte Carlo every K, K = 1
    included, uses the ratio of cumulative sums (one array of shape (sets, 32) per draw);
  - P is the residual of np.ones((1, R)) @ M(t), rounded to float32; x-bar = X.mean(axis=1);
  - probe_ratio: b = rho_p(t) sqrt(E[s_1^2](t)) with E[s_1^2] from model.ref_scale_moments;
  - the sums s1, s2 of the records are the sums of u / b and (u / b)^2 over the inferences
    (protocol), so sigma_sim and mean_sim are b times the pooled spread and mean of u / b;
  - G0(x) = #{pooled |u(t0)| / theta > x} / n; the bisection compares the integer sum of the
    counts with n_s n G0(1), F(mid) > target moves the lower end, the upper end is taken. The
    equation F(c) = G0(1) holds on a plateau of the step function F, one crossing wide, so c(t)
    is compared at TOL_MIX; c(t) is flagged at the bound when it lies within 1e-9 of either
    end of [mix_c_lo, mix_c_hi];
  - the configuration index of the bootstrap seed and the order of the weight draws are not
    stated: the index in the grid of 36 (E3's order) and in the run's list, and the E3.1 order
    (per replicate the calibration draws, then the evaluation draws) and the blocked order (all
    calibration replicates, then all evaluation replicates) are tried, and the one that
    reproduces the stored weights is stated;
  - the standard error of E[s_K^2] (Monte Carlo) and sigma_sim (the pooled spread of u over
    the evaluation ensemble) are accepted with ddof 0 or 1; the standard error of sigma_sim is
    the leave-one-array-out jackknife of the pooled spread;
  - c(t) of a configuration whose calibration ensemble is not rebuilt is checked against a
    bracket from the stored calibration histograms: within a cell the exact G0 lies between the
    counts of the cells above it and those including it (queries outside [1/4, 4] widen it);
    --rebuild-cal-all rebuilds the calibration ensemble, and so the exact c(t), of every
    configuration;
  - p_bca of a difference: z0 and the acceleration of bca_interval; with G the bootstrap level
    of 0 and w = Phi^-1(G) - z0, the BCa endpoint of the one-sided level alpha reaches 0 at
    z_alpha = w / (1 + a w) - z0, and p = 2 min(alpha, 1 - alpha), at most 1 and at least 1/B.
    The level G of 0 is not fixed by the protocol: mid-ties (as z0) clipped to [1/(2B),
    1 - 1/(2B)] is the first reading; <= 0, < 0, the inverse of the linear percentile and the
    unclipped mid-ties level are tried in turn, and the one that reproduces every row is stated;
  - Holm's step-down adjustment of p_bca over the four primary claims; in primary.csv the
    bounds over t are those of the false-alarm rate (largest BCa upper bound, largest of the
    BCa and percentile upper bounds, smallest BCa lower bound), within_budget is the largest
    BCa upper bound at most the budget, within_budget_and_not_below adds the smallest BCa
    lower bound at or above fpr_lo; in the log, the count of configurations with a lower bound
    below fpr_lo is accepted among those within budget by the BCa bound or by the larger bound
    (the reading is stated);
  - coverage at t0: one interval per class and configuration, that of band_direct (plain)
    and probe_direct (probe); at t0 every rule of a class has the same rate and interval.

Usage (from the repository root):
  python3 -B experiments/E3.2/independent/e32_check.py --run results/E3.2/<runstamp>
         [--n-eval N] [--confs "0.04,16,1;0.02,16,1"] [--rebuild-cal-all] [--e31-run DIR] [--log FILE]
The report is printed and written to <run>/independent_check.txt.
Exit status 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
# One BLAS thread: the thread counts must be set before numpy loads its BLAS.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import NormalDist  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]

from pcm_drift import checksum, encodings, model  # noqa: E402
from pcm_drift.drift_model import conductance_at, mu_nu  # noqa: E402
from pcm_drift.provenance import present_names, same_version  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_2_config import E32Config, RULES as PLAN_RULES  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
import quantile_tie  # noqa: E402
from E3_1_backtest_scale import (ENC_ID, bca_interval, binom_tail, build_array,  # noqa: E402
                                 edges_of, percentile_interval, quantile_from_hist, spreads)
from E9_measured_statistics import window_top  # noqa: E402

# ----------------------------------------------------------------------------------------
# what the protocol fixes
# ----------------------------------------------------------------------------------------
ENC = "b"
SIGMA_GRID = (0.005, 0.01, 0.02, 0.04)
M_GRID = (8, 16, 32)
C_GRID = (1, 2, 3)
T_GRID_FULL = tuple(float(10 ** k) for k in range(9))
KS = (1, 2, 4, 8, 16, 32)
FPR0 = 0.01
SEED_E3 = 20260821
PROTOCOL_RULES = (
    ("band_direct", "direct", 0, "band"),
    ("band_ratio", "ratio", 1, "band"),
    ("band_ratio_K2", "ratio", 2, "band"),
    ("band_ratio_K4", "ratio", 4, "band"),
    ("band_ratio_K8", "ratio", 8, "band"),
    ("band_ratio_K16", "ratio", 16, "band"),
    ("band_ratio_K32", "ratio", 32, "band"),
    ("mixq_ratio", "ratio", 1, "mixq"),
    ("probe_direct", "direct", 0, "probe"),
    ("probe_ratio", "ratio", 1, "probe"),
    ("mixq_probe_ratio", "ratio", 1, "mixq_probe"),
)
CLASS_OF_KIND = {"band": "plain", "mixq": "plain", "probe": "probe", "mixq_probe": "probe"}
CLASSES = ("plain", "probe")
MIX_RULE = {"plain": "mixq_ratio", "probe": "mixq_probe_ratio"}
DIRECT_RULE = {"plain": "band_direct", "probe": "probe_direct"}
LAW_KINDS = ("band", "probe")
METRICS = ("fpr", "alarm")
CONTRAST_BASES = ("band_ratio", "band_direct")
PROTOCOL_E32 = dict(encoding="b", branch_ref_cal=35, branch_ref_eval=45, k_max=32,
                    seed_base=20261227, branch_bootstrap=37, branch_ref_mc=39,
                    mix_c_lo=0.05, mix_c_hi=1000.0, mix_steps=60,
                    primary_rules=["band_ratio_K8", "mixq_ratio", "band_direct", "probe_direct"],
                    primary_conf=[0.04, 16, 1], fpr_lo=0.005)
PROTOCOL_E32_FULL = dict(n_cal=500, n_eval=500, n_ref_mc=200_000)
PROTOCOL_E31 = dict(branch_cal_device=15, branch_cal_inputs=16, branch_eval_device=25,
                    branch_eval_inputs=26, hist_lo=0.25, hist_hi=4.0, hist_bins=2048,
                    ci_level=0.95, fpr_budget_ucb=0.015)
PROTOCOL_E31_FULL = dict(n_mvm=2000, n_boot=2000)
R3_CONFS = ((0.04, 16, 1), (0.02, 16, 1), (0.04, 8, 3))
E31_FORMAL = REPO / "results" / "E3.1" / "20261220_0404"
LAW_FLAG = 0.05
OUTPUTS = ("config.json", "fpr.csv", "contrasts.csv", "laws.csv", "calibration.csv")
CODE_UNDER_TEST = "experiments/E3.2/E3_2_ratio_robustness.py"
THIS_SCRIPT = "experiments/E3.2/independent/e32_check.py"

TOL_LAW = 1e-9        # laws recomputed exactly (relative)
TOL_MIX = 1e-6        # c(t) from the exact empirical G0 (one plateau of the step function)
TOL_REC = 1e-12       # values recomputed from the records (relative)
TOL_SUM = 1e-10       # sums of u and u^2 (relative to the largest |value| of the block)
TOL_SCALE = 1e-12     # ratio scales (relative)
TOL_SPREAD = 1e-10    # spread columns (frozen_array_part on the unit scale of a share)
TOL_LOG = 5.01e-5     # values printed to four decimals in the run log
BRACKET_STEPS = 22    # bisection steps of the bracket of c(t) from the stored histograms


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
    """Collects the largest deviation of every named check; one report line per check."""

    def __init__(self):
        self.items = {}

    def _item(self, name, kind, tol=None):
        if name not in self.items:
            self.items[name] = dict(kind=kind, tol=tol, n=0, bad=0, dev=0.0, where="", info="")
        return self.items[name]

    def _shape_ok(self, it, a, b, where):
        if np.shape(a) != np.shape(b):
            it["bad"] += 1
            it["n"] += 1
            it["dev"] = np.inf
            it["where"] = f"{where} shape {np.shape(a)} vs {np.shape(b)}"
            return False
        return True

    def rel(self, name, mine, ref, tol, where=""):
        it = self._item(name, "rel", tol)
        if not self._shape_ok(it, mine, ref, where):
            return
        mine = np.atleast_1d(np.asarray(mine, dtype=float))
        ref = np.atleast_1d(np.asarray(ref, dtype=float))
        d = reldev(mine, ref).ravel()
        it["n"] += d.size
        if d.size == 0:
            return
        nb = int(np.count_nonzero(d > tol))
        it["bad"] += nb
        k = int(np.argmax(d))
        if d[k] > it["dev"] or (nb and not it["where"]):
            it["dev"] = float(d[k])
            idx = np.unravel_index(k, mine.shape)
            it["where"] = f"{where} {tuple(int(i) for i in idx)}".strip() if mine.size > 1 else where
            it["info"] = f"{mine.ravel()[k]:.12g} vs {ref.ravel()[k]:.12g}"

    def scaled(self, name, mine, ref, tol, where="", scale=None):
        """max |mine - ref| / scale over the block (scale: max |ref| unless given)."""
        it = self._item(name, "scaled", tol)
        if not self._shape_ok(it, mine, ref, where):
            return
        mine = np.atleast_1d(np.asarray(mine, dtype=float))
        ref = np.atleast_1d(np.asarray(ref, dtype=float))
        if scale is None:
            scale = float(np.max(np.abs(ref))) if ref.size else 1.0
        d = np.abs(mine - ref).ravel() / (scale if scale > 0 else 1.0)
        d = np.where(np.isnan(d), np.inf, d)
        it["n"] += d.size
        if d.size == 0:
            return
        nb = int(np.count_nonzero(d > tol))
        it["bad"] += nb
        k = int(np.argmax(d))
        if d[k] > it["dev"] or (nb and not it["where"]):
            it["dev"] = float(d[k])
            idx = np.unravel_index(k, mine.shape)
            it["where"] = f"{where} {tuple(int(i) for i in idx)}".strip()
            it["info"] = f"{mine.ravel()[k]:.12g} vs {ref.ravel()[k]:.12g}"

    def exact(self, name, mine, ref, where=""):
        it = self._item(name, "exact")
        if not self._shape_ok(it, mine, ref, where):
            return
        mine = np.atleast_1d(np.asarray(mine))
        ref = np.atleast_1d(np.asarray(ref))
        neq = (mine != ref).ravel()
        it["n"] += neq.size
        nb = int(np.count_nonzero(neq))
        if nb:
            it["bad"] += nb
            diff = np.abs(mine.astype(float) - ref.astype(float)).ravel()
            diff = np.where(np.isnan(diff), np.inf, diff)
            k = int(np.argmax(diff))
            if diff[k] >= it["dev"]:
                it["dev"] = float(diff[k])
                idx = np.unravel_index(k, mine.shape)
                it["where"] = f"{where} {tuple(int(i) for i in idx)}".strip()
                it["info"] = f"{mine.ravel()[k]} vs {ref.ravel()[k]}"

    def dev(self, name, d, tol, where="", info=""):
        """A deviation computed by the caller."""
        it = self._item(name, "rel", tol)
        it["n"] += 1
        d = float(d) if np.isfinite(d) else np.inf
        if d > tol:
            it["bad"] += 1
        if d > it["dev"] or (d > tol and not it["where"]):
            it["dev"] = d
            it["where"] = where
            it["info"] = info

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
            if it["kind"] in ("rel", "scaled"):
                val = f"max dev {it['dev']:.1e} (tol {it['tol']:.0e}, n={it['n']})"
            elif it["kind"] == "exact":
                val = f"{it['bad']} of {it['n']} differ" + (f", max |diff| {it['dev']:g}" if it["bad"] else "")
            else:
                val = f"{it['bad']} of {it['n']} fail"
            tail = ""
            if not ok:
                tail = f"  [worst at {it['where']}" + (f": {it['info']}" if it["info"] else "") + "]"
                if it["n"] == 0:
                    tail = "  [nothing compared]"
            out.append(f"{name:<{width}}  {val:<48} {'ok' if ok else 'MISMATCH'}{tail}")
        return out, ok_all


# ----------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------
def relpath(p):
    return os.path.relpath(Path(p).resolve(), REPO)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fnum(s):
    if s is None or s == "":
        return math.nan
    return float(s)


def tkey(t):
    return f"{float(t):.6g}"


def jnorm(x):
    return json.loads(json.dumps(x))


def from_plan(cls, d):
    return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()})


def tag_of(conf):
    sig, m, c = conf
    return f"b_s{sig:g}_m{m}_c{c}_ratio"


def conf_of_row(r):
    return (float(r["sigma_nu"]), int(r["m"]), int(r["c"]))


def grid_index(conf):
    sig, m, c = conf
    return SIGMA_GRID.index(sig) * len(M_GRID) * len(C_GRID) + M_GRID.index(m) * len(C_GRID) + C_GRID.index(c)


def window_rule(q_all, log_e, lo_min, hi_min):
    """The stored-cell window of E3.1 / E9: at least [lo_min, hi_min], widened to every factor."""
    lo = min(lo_min, float(np.min(q_all)))
    hi = max(hi_min, float(np.max(q_all)))
    j_lo = max(int(np.searchsorted(log_e, np.log(lo), side="left")) - 1, 1)
    j_hi = min(int(np.searchsorted(log_e, np.log(hi), side="left")), len(log_e) - 2)
    return j_lo, j_hi


def window_cells(stat, thr, j_lo, j_hi):
    """Counts of cells j_lo ... j_hi + 1 (cell i: i thresholds strictly below) and above them."""
    idx = np.searchsorted(thr, np.ravel(stat), side="left")
    cells = np.bincount(np.clip(idx, j_lo - 1, j_hi + 2) - (j_lo - 1), minlength=j_hi - j_lo + 4)[1:-1]
    return cells.astype(np.int64), int(np.count_nonzero(idx >= j_hi + 2))


def exceed_q(ctw, cells, log_e, j_lo, qs):
    """Exceedances at q times the stored threshold for every q: (n, T, len(qs)), and whether
    every q lies inside the stored cells. ctw = window_top(cells, above)."""
    lq = np.log(np.asarray(qs, dtype=float))
    j = np.searchsorted(log_e, lq, side="left") - 1          # e[j] < q <= e[j+1]
    k = j + 1 - j_lo
    W = cells.shape[-1]
    inside = bool(np.all((k >= 0) & (k <= W - 1)))
    kk = np.clip(k, 0, W - 1)
    jj = np.clip(j, 0, len(log_e) - 2)
    part = (log_e[jj + 1] - lq) / (log_e[jj + 1] - log_e[jj])
    return ctw[:, :, kk + 1] + part[None, None, :] * cells[:, :, kk], inside


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    m = len(ps)
    order = np.argsort(ps, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[idx]))
        adj[idx] = run
    return adj


PHI, PHI_INV = NormalDist().cdf, NormalDist().inv_cdf
# readings of the bootstrap level of 0 in the inversion of the BCa interval: (name, ties, clipped)
P_READINGS = (("mid-ties, clipped as z0", "mid", True), ("<= 0, clipped as z0", "le", True),
              ("< 0, clipped as z0", "lt", True), ("inverse of the linear percentile", "interp", True),
              ("mid-ties, unclipped", "mid", False))


def bca_p_all(boot, est, jackknives):
    """Two-sided p value from inverting the BCa interval at 0, for every reading of P_READINGS.

    z0 and the acceleration are those of bca_interval. With G the bootstrap level of 0 and
    w = Phi^-1(G) - z0, the BCa endpoint of the one-sided level alpha reaches 0 for
    z_alpha = w / (1 + a w) - z0; p = 2 min(alpha, 1 - alpha), at most 1 and at least 1/B."""
    boot = np.asarray(boot, dtype=float)
    B = len(boot)
    frac = (np.sum(boot < est) + 0.5 * np.sum(boot == est)) / B
    frac = min(max(frac, 0.5 / B), 1.0 - 0.5 / B)
    z0 = PHI_INV(frac)
    num, den = 0.0, 0.0
    for jk in jackknives:
        n = len(jk)
        u = (n - 1) * (jk.mean() - jk)
        num += float((u ** 3).sum()) / n ** 3
        den += float((u ** 2).sum()) / n ** 2
    a = num / (6.0 * den ** 1.5) if den > 0 else 0.0
    n_lt, n_eq = int(np.sum(boot < 0)), int(np.sum(boot == 0))
    srt = np.sort(boot)
    out = {}
    for name, ties, clip in P_READINGS:
        if ties == "mid":
            g = (n_lt + 0.5 * n_eq) / B
        elif ties == "le":
            g = (n_lt + n_eq) / B
        elif ties == "lt":
            g = n_lt / B
        else:   # the level q with np.percentile(boot, 100 q) = 0 (linear interpolation)
            i = int(np.searchsorted(srt, 0.0, side="right")) - 1
            if i < 0:
                g = 0.0
            elif i >= B - 1:
                g = 1.0
            else:
                lo_, hi_ = srt[i], srt[i + 1]
                g = (i + (0.0 - lo_) / (hi_ - lo_)) / (B - 1) if hi_ > lo_ else i / (B - 1)
        if clip:
            g = min(max(g, 0.5 / B), 1.0 - 0.5 / B)
        if g <= 0.0 or g >= 1.0:
            p = 0.0
        else:
            w = PHI_INV(g) - z0
            alpha = PHI(w / (1.0 + a * w) - z0)
            p = 2.0 * min(alpha, 1.0 - alpha)
        out[name] = max(min(p, 1.0), 1.0 / B)
    return out


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------
# Monte Carlo of the reference cells (protocol "Monte Carlo of the reference cells")
# ----------------------------------------------------------------------------------------
class RefMC:
    """E[s_K], E[s_K^2] with standard errors, and the samples of s_1, per t, for one sigma_nu."""

    def __init__(self, si, sig, tg, cfg, e32):
        n, kmax = e32.n_ref_mc, e32.k_max
        rng = np.random.default_rng(np.random.SeedSequence([e32.seed_base, e32.branch_ref_mc, si]))
        eps = rng.standard_normal((n, kmax))
        eta = rng.standard_normal((n, kmax))
        g0 = np.maximum(cfg.ref_g0 * (1.0 + cfg.sigma_p * eps), cfg.g0_floor)
        del eps
        nu = np.clip(mu_nu(g0, g_min=cfg.g_min, g_max=cfg.g_max, nu_hi=cfg.nu_hi, nu_lo=cfg.nu_lo)
                     + sig * eta, cfg.nu_clip[0], cfg.nu_clip[1])
        del eta
        idx = np.array(KS) - 1
        c0 = np.cumsum(g0, axis=1)[:, idx]
        T = len(tg)
        self.n = n
        self.es = np.empty((T, len(KS)))
        self.es2 = np.empty((T, len(KS)))
        self.se = {0: np.empty((T, len(KS))), 1: np.empty((T, len(KS)))}
        self.s1 = []
        for ti, t in enumerate(tg):
            sk = c0 / np.cumsum(conductance_at(g0, nu, t), axis=1)[:, idx]
            s2 = sk * sk
            self.es[ti] = sk.mean(axis=0)
            self.es2[ti] = s2.mean(axis=0)
            for dd in (0, 1):
                self.se[dd][ti] = np.std(s2, axis=0, ddof=dd) / math.sqrt(n)
            self.s1.append(sk[:, 0].copy())
        del g0, nu, c0


# ----------------------------------------------------------------------------------------
# laws (protocol "Rules")
# ----------------------------------------------------------------------------------------
class Laws:
    """Every time factor and law sigma of one configuration."""

    def __init__(self, conf, tg, p, mc):
        sig, m, c = conf
        R = p.R
        md = [model.r_moments(ENC, m, math.log(t), sig, p, False, lam_scale=c) for t in tg]
        mr = [model.r_moments(ENC, m, math.log(t), sig, p, True, lam_scale=c) for t in tg]
        q = [model.ref_scale_moments(math.log(t), sig, p) for t in tg]
        self.mu_d = np.array([x[0] for x in md])
        self.sd_d = np.array([x[1] for x in md])
        self.sd_r = np.array([x[1] for x in mr])
        self.es_q = np.array([x[0] for x in q])
        self.es2_q = np.array([x[1] for x in q])
        self.rho_d = self.sd_d / self.sd_d[0]
        self.rho_r = self.sd_r / self.sd_r[0]
        var_delta = (self.sd_d ** 2 - (R / 12.0) * (2.0 * self.mu_d / R) ** 2) * 3.0 / R
        self.sd_p = np.sqrt((R - 1) / 12.0 * var_delta)
        self.rho_p = self.sd_p / self.sd_p[0]
        self.sd_k, self.rho_k = {}, {}
        for i, K in enumerate(KS):
            v = mc.es2[:, i] * (self.sd_d ** 2 + self.mu_d ** 2) - (mc.es[:, i] * self.mu_d) ** 2
            self.sd_k[K] = np.sqrt(v)
            self.rho_k[K] = self.sd_k[K] / self.sd_k[K][0]
        self.rho_dir = {"plain": self.rho_d, "probe": self.rho_p}
        self.mix = {}             # c(t) per class, set from the calibration ensemble
        self.mix_target = {}
        self.mix_at_bound = {}

    def base(self, ro, kc, kind):
        ratio = ro == "ratio"
        if kind == "band":
            if not ratio:
                return self.rho_d
            return self.rho_r if kc == 1 else self.rho_k[kc]
        if kind == "probe":
            return self.rho_p * np.sqrt(self.es2_q) if ratio else self.rho_p
        if kind in ("mixq", "mixq_probe"):
            return self.mix.get(CLASS_OF_KIND[kind])
        raise ValueError(kind)

    def sigma_law(self, ro, kc, kind):
        ratio = ro == "ratio"
        if kind == "band":
            if not ratio:
                return self.sd_d
            return self.sd_r if kc == 1 else self.sd_k[kc]
        if kind == "probe":
            return self.sd_p * np.sqrt(self.es2_q) if ratio else self.sd_p
        raise ValueError(kind)


def mixture_exact(xs, s1_mc, rho_dir, lo, hi, steps):
    """c(t) from the exact empirical survival function of the sorted pooled values xs."""
    n = xs.size
    k0 = n - int(np.searchsorted(xs, 1.0, side="right"))
    T = len(s1_mc)
    c = np.ones(T)
    for ti in range(1, T):
        s = np.sort(s1_mc[ti])[::-1] * rho_dir[ti]      # descending, so the queries ascend
        ns = s.size
        tgt = k0 * ns
        a, b = math.log(lo), math.log(hi)
        for _ in range(steps):
            mid = 0.5 * (a + b)
            tot = ns * n - int(np.searchsorted(xs, math.exp(mid) / s, side="right").sum())
            if tot > tgt:
                a = mid
            else:
                b = mid
        c[ti] = math.exp(b)
    return c, k0 / n


def mixture_bracket(hcal_tot, log_e, s1_mc, rho_dir, lo, hi, steps):
    """Bounds of c(t) from the pooled calibration histogram: for e_j < x <= e_{j+1} the exact
    G0(x) lies between the counts of the cells >= j + 2 and >= j + 1."""
    H = np.asarray(hcal_tot, dtype=np.int64)
    ctop = np.concatenate([np.cumsum(H[::-1])[::-1], [0]])          # ctop[i] = cells >= i
    mid_edge = int(np.argmin(np.abs(log_e)))                        # e = 1
    k0 = int(ctop[mid_edge + 1])
    n = int(ctop[0])
    T = len(s1_mc)
    lo_c, hi_c = np.ones(T), np.ones(T)
    for ti in range(1, T):
        ls = np.sort(np.log(s1_mc[ti] * rho_dir[ti]))[::-1]
        tgt = k0 * ls.size
        res = []
        for which in (1, 2):            # 1: upper bound of G0, 2: lower bound of G0
            a, b = math.log(lo), math.log(hi)
            for _ in range(steps):
                mid = 0.5 * (a + b)
                j = np.searchsorted(log_e, mid - ls, side="left") - 1
                tot = int(ctop[j + which].sum())
                if tot > tgt:
                    a = mid
                else:
                    b = mid
            res.append((a, b))
        hi_c[ti] = math.exp(res[0][1])   # F_upper(c) <= target implies F(c) <= target
        lo_c[ti] = math.exp(res[1][0])   # F_lower(c) > target implies F(c) > target
    return lo_c, hi_c, k0 / n


# ----------------------------------------------------------------------------------------
# arrays and statistics (protocol "Ensembles", "Reference cells", "Statistics")
# ----------------------------------------------------------------------------------------
def extra_refs(conf, a, branch, cfg, e32):
    sig, m, c = conf
    si, mi, ci = SIGMA_GRID.index(sig), M_GRID.index(m), C_GRID.index(c)
    rng = np.random.default_rng(np.random.SeedSequence([SEED_E3, branch, a, ENC_ID[ENC], si, mi, ci]))
    cells = [encodings._make_ref(rng, sig, cfg) for _ in range(e32.k_max - 1)]
    return np.array([x.g0 for x in cells]), np.array([x.nu for x in cells])


def array_scales(state, g0x, nux, t):
    g0 = np.concatenate([[state.ref_ratio.g0], g0x])
    nu = np.concatenate([[state.ref_ratio.nu], nux])
    idx = np.array(KS) - 1
    s = np.cumsum(g0)[idx] / np.cumsum(conductance_at(g0, nu, t))[idx]
    s[0] = encodings._ratio_scale(state, float(t), True)
    return s


def residual_pair(state, layout, X, xbar, t, cfg):
    """(r, probe statistic) at t, both N x K: r rounded to float32, P likewise."""
    M, _ = encodings.effective_matrix(state, layout, float(t), False, cfg)
    r = checksum.residuals(X @ M, layout).astype(np.float32).astype(np.float64)
    P = checksum.residuals(np.ones((1, cfg.R)) @ M, layout).astype(np.float32).astype(np.float64)
    return r, r - xbar[:, None] * P


# ----------------------------------------------------------------------------------------
# part 1: plan and files
# ----------------------------------------------------------------------------------------
def check_plan(chk, cj, plan, smoke):
    e31p, e32p = plan.get("e31", {}), plan.get("e32", {})
    chk.flag("plan: config of config.json equal to the plan's E3.2 parameters", cj.get("config") == e32p)
    for k, v in PROTOCOL_E32.items():
        chk.flag("plan: E3.2 constants of the protocol (seeds, branches, K, mixture, primary)",
                 jnorm(e32p.get(k)) == jnorm(v), f"{k}: {e32p.get(k)} vs {v}")
    for k, v in PROTOCOL_E31.items():
        chk.flag("plan: E3.1 constants of the protocol (branches, cells, intervals, budget)",
                 jnorm(e31p.get(k)) == jnorm(v), f"{k}: {e31p.get(k)} vs {v}")
    chk.flag("plan: rules equal E3_2_config.RULES and the protocol's table",
             jnorm(plan.get("rules")) == jnorm(PLAN_RULES) == jnorm(PROTOCOL_RULES))
    e3 = E3Config()
    e3_ok = (e3.seed_base == SEED_E3 and e3.fpr0 == FPR0 and tuple(e3.sigma_nu_grid) == SIGMA_GRID
             and tuple(e3.m_grid) == M_GRID and tuple(e3.c_grid) == C_GRID
             and tuple(float(t) for t in e3.t_rel_grid) == T_GRID_FULL)
    chk.flag("plan: E3Config grid, seed and FPR0 equal the protocol", e3_ok)
    full_confs = [[s, m, c] for s in SIGMA_GRID for m in M_GRID for c in C_GRID]
    confs = jnorm(plan.get("configurations", []))
    tg = [float(t) for t in plan.get("t_grid", [])]
    if not smoke:
        chk.flag("plan: E3.2 parameters equal E3_2_config (full run)", e32p == jnorm(dataclasses.asdict(E32Config())))
        chk.flag("plan: E3.1 parameters equal E3_1_config (full run)", e31p == jnorm(dataclasses.asdict(E31Config())))
        for k, v in PROTOCOL_E32_FULL.items():
            chk.flag("plan: full sizes of the protocol", e32p.get(k) == v, f"{k}: {e32p.get(k)} vs {v}")
        for k, v in PROTOCOL_E31_FULL.items():
            chk.flag("plan: full sizes of the protocol", e31p.get(k) == v, f"{k}: {e31p.get(k)} vs {v}")
        chk.flag("plan: the 36 configurations of encoding b in E3's order", confs == jnorm(full_confs))
        chk.flag("plan: time grid 10^0 ... 10^8", tuple(tg) == T_GRID_FULL)
    else:
        full32 = jnorm(dataclasses.asdict(E32Config()))
        full31 = jnorm(dataclasses.asdict(E31Config()))
        d32 = [f"{k} {e32p.get(k)} (plan {full32[k]})" for k in full32 if e32p.get(k) != full32[k]]
        d31 = [f"{k} {e31p.get(k)} (plan {full31[k]})" for k in full31 if e31p.get(k) != full31[k]]
        chk.note("(note) smoke run, reduced sizes",
                 "; ".join(d32 + d31 + [f"{len(confs)} configurations", f"t/t0 {', '.join(f'{t:g}' for t in tg)}"]))
        chk.flag("plan: smoke changes only sizes",
                 all(k in ("n_cal", "n_eval", "n_ref_mc") for k in full32 if e32p.get(k) != full32[k])
                 and all(k in ("n_mvm", "n_boot", "n_cal", "n_eval", "n_eval_main") for k in full31
                         if e31p.get(k) != full31[k]))
        chk.flag("plan: smoke configurations and times inside the protocol's grid",
                 all(cf in jnorm(full_confs) for cf in confs) and all(t in T_GRID_FULL for t in tg)
                 and tg[:1] == [1.0] and tg == sorted(tg))


def check_hashes(chk, cj):
    """Every hashed input of the run, except the experiment code (not read here) and this script,
    has the hash recorded at the start of the run."""
    rec = present_names(cj.get("input_sha256", {}))
    bad = []
    n = 0
    for k, v in rec.items():
        if k in (CODE_UNDER_TEST, THIS_SCRIPT):
            continue
        n += 1
        if not same_version(REPO, k, v):
            bad.append(k)
    chk.flag("files: hashed inputs of the run (library, configs, protocol, E3.1/E3/E1/E9 modules) "
             "equal the files or a version of them in the history", n > 0 and not bad, ", ".join(bad) or "none recorded")
    for need in ("experiments/E3.2/E3_2_config.py", "experiments/E3.2/E3_2_protocol.md", "experiments/E3.1/E3_1_backtest_scale.py",
                 "experiments/E9/E9_measured_statistics.py", "src/pcm_drift/model.py", "src/pcm_drift/encodings.py"):
        chk.flag("files: the inputs used here are among the run's hashed inputs", need in rec, need)
    mine = sha256(Path(__file__))
    chk.note("(note) check script hash at the start of the run",
             "none (the script did not exist)" if rec.get(THIS_SCRIPT) is None else
             ("equal to this script" if rec.get(THIS_SCRIPT) == mine else "differs from this script"))


class Tabs:
    def __init__(self, run):
        self.missing = [n for n in OUTPUTS if not (run / n).exists()]
        self.raw = {}
        for n in ("fpr", "contrasts", "laws", "calibration", "primary"):
            p = run / f"{n}.csv"
            self.raw[n] = read_csv(p) if p.exists() else []
        self.has_primary = (run / "primary.csv").exists()
        self.by_conf = {}
        for n in ("fpr", "contrasts", "laws", "calibration"):
            d = {}
            for r in self.raw[n]:
                d.setdefault(conf_of_row(r), []).append(r)
            self.by_conf[n] = d

    def of(self, name, conf):
        return self.by_conf[name].get(conf, [])


def same_cell(a, b):
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def check_partials(chk, run, tabs, confs):
    keymap = {"fpr": "fpr", "contrasts": "contrasts", "laws": "laws", "cal": "calibration"}
    agg = {k: [] for k in keymap}
    for cf in confs:
        tag = tag_of(cf)
        p = run / "partial" / f"{tag}.json"
        chk.flag("files: partial/<configuration>.json and records/<configuration>.npz present",
                 p.exists() and (run / "records" / f"{tag}.npz").exists(), tag)
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for k in keymap:
            agg[k] += d.get(k, [])
        ok = d.get("ok", {})
        chk.flag("files: the run's own R2 flags in partial/<configuration>.json true",
                 bool(ok) and all(bool(x) for x in ok.values()), f"{tag}: {ok}")
    for k, csvname in keymap.items():
        rows = tabs.raw[csvname]
        part = agg[k]
        ok = len(rows) == len(part)
        bad = ""
        if ok:
            for i, (r, q) in enumerate(zip(rows, part)):
                if not set(q.keys()) <= set(r.keys()):
                    ok, bad = False, f"row {i} columns {sorted(set(q.keys()) - set(r.keys()))}"
                    break
                for c_ in r:
                    pv = q.get(c_, "")
                    pv = "" if pv is None else (str(pv) if not isinstance(pv, str) else pv)
                    if not same_cell(r[c_], pv):
                        ok, bad = False, f"row {i} column {c_}: {r[c_]} vs {pv}"
                        break
                if not ok:
                    break
        else:
            bad = f"{len(rows)} CSV rows vs {len(part)} partial rows"
        chk.flag(f"files: partial rows equal {csvname}.csv rows", ok, bad)


def is_ref_row(r):
    return r.get("es2_quadrature", "") not in ("", None)


def check_rowsets(chk, tabs, confs, tg, rules, primary_present):
    names = [r[0] for r in rules]
    law_rules = [r[0] for r in rules if r[3] in LAW_KINDS]
    exp = {k: [] for k in ("fpr", "contrasts", "laws", "calibration", "primary")}
    for cf in confs:
        for rn in names:
            for t in tg:
                exp["fpr"].append((cf, rn, tkey(t)))
        for base in CONTRAST_BASES:
            for rn in names:
                if rn == base:
                    continue
                for met in METRICS:
                    for t in tg:
                        exp["contrasts"].append((cf, rn, base, met, tkey(t)))
        for t in tg:
            for rn in law_rules:
                exp["laws"].append((cf, rn, tkey(t)))
            exp["laws"].append((cf, "<reference cells>", tkey(t)))
        for cl in CLASSES:
            exp["calibration"].append((cf, cl))
    if primary_present:
        exp["primary"] = [(rn,) for rn in PROTOCOL_E32["primary_rules"]]
    got = {
        "fpr": [(conf_of_row(r), r["rule"], tkey(r["t_rel"])) for r in tabs.raw["fpr"]],
        "contrasts": [(conf_of_row(r), r["rule"], r["base"], r["metric"], tkey(r["t_rel"]))
                      for r in tabs.raw["contrasts"]],
        "laws": [(conf_of_row(r), "<reference cells>" if is_ref_row(r) else r["rule"], tkey(r["t_rel"]))
                 for r in tabs.raw["laws"]],
        "calibration": [(conf_of_row(r), r["class"]) for r in tabs.raw["calibration"]],
        "primary": [(r.get("rule"),) for r in tabs.raw["primary"]],
    }
    for k in exp:
        if k == "primary" and not primary_present and not tabs.has_primary:
            continue
        ok = sorted(exp[k], key=str) == sorted(got[k], key=str) and len(set(got[k])) == len(got[k])
        miss = sorted(set(exp[k]) - set(got[k]), key=str)[:2]
        extra = sorted(set(got[k]) - set(exp[k]), key=str)[:2]
        chk.flag(f"csv: row set of {k}.csv", ok,
                 f"{len(got[k])} rows, {len(exp[k])} expected; missing {miss}; unexpected {extra}")
    refs = sorted({r["rule"] for r in tabs.raw["laws"] if is_ref_row(r)})
    chk.note("(info) laws.csv: label of the reference-cell rows", ", ".join(refs) or "none")


# ----------------------------------------------------------------------------------------
# part 2 and 3: laws, calibration pass, rebuild of evaluation arrays
# ----------------------------------------------------------------------------------------
def calibration_pass(conf, cfg, e3, e31, e32, N, edges):
    """Every calibration array at t0: theta and histograms of both classes, sorted pools of
    |u| / theta for G0."""
    sig, m, c = conf
    K = cfg.C // m
    n_cal = e32.n_cal
    vals = {cl: np.empty((n_cal, N * K)) for cl in CLASSES}
    for a in range(n_cal):
        state, layout, X = build_array(ENC, sig, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs,
                                       cfg, e3, N)
        r, pr = residual_pair(state, layout, X, X.mean(axis=1), 1.0, cfg)
        vals["plain"][a] = np.abs(r).ravel()
        vals["probe"][a] = np.abs(pr).ravel()
    theta, hcal, pools = {}, {}, {}
    for cl in CLASSES:
        v = vals.pop(cl)
        theta[cl] = float(np.quantile(v, 1.0 - FPR0, method="linear"))
        thr = theta[cl] * edges
        hcal[cl] = np.stack([np.bincount(np.searchsorted(thr, v[a], side="left"), minlength=len(edges) + 1)
                             for a in range(n_cal)])
        x = v.ravel() / theta[cl]
        del v
        x.sort()
        pools[cl] = x
    return theta, hcal, pools




def rebuild_eval(chk, conf, Z, laws, theta, cfg, e3, e31, e32, N, tg, rules, edges, n_chk):
    """The first n_chk evaluation arrays at every t, and the ratio scales of every array."""
    sig, m, c = conf
    tag = tag_of(conf)
    n_eval = e32.n_eval
    bases = {r[0]: laws.base(r[1], r[2], r[3]) for r in rules}
    windows = {cl: tuple(int(v) for v in Z[f"class_{cl}__window"]) for cl in CLASSES}
    for a in range(n_eval):
        state, layout, X = build_array(ENC, sig, m, c, a, e31.branch_eval_device, e31.branch_eval_inputs,
                                       cfg, e3, N)
        g0x, nux = extra_refs(conf, a, e32.branch_ref_eval, cfg, e32)
        sc = np.stack([array_scales(state, g0x, nux, t) for t in tg])
        chk.rel("rebuild: ratio scales s_K of every evaluation array and K against the records",
                sc, Z["scales"][a], TOL_SCALE, f"{tag} array {a}")
        if a >= n_chk:
            continue
        xbar = X.mean(axis=1)
        for ti, t in enumerate(tg):
            r, pr = residual_pair(state, layout, X, xbar, t, cfg)
            w = f"{tag} array {a} t/t0={t:g}"
            for name, ro, kc, kind in rules:
                cl = CLASS_OF_KIND[kind]
                bu = r if cl == "plain" else pr
                u = sc[ti, KS.index(kc)] * bu if ro == "ratio" else bu
                b = float(bases[name][ti])
                thr = theta[cl] * b
                x = np.abs(u)
                ex = x > thr
                wn = f"{w} {name}"
                chk.exact("rebuild: exceedances per group (cnt) of every rule", ex.sum(axis=0),
                          Z[f"{name}__cnt"][a, ti], wn)
                chk.exact("rebuild: alarmed inferences (any) of every rule", int(ex.any(axis=1).sum()),
                          int(Z[f"{name}__any"][a, ti]), wn)
                ref12 = np.concatenate([Z[f"{name}__s1"][a, ti], Z[f"{name}__s2"][a, ti]])
                v = u / b
                chk.scaled("rebuild: sums of u / b and (u / b)^2 per group (s1, s2)",
                           np.concatenate([v.sum(axis=0), (v * v).sum(axis=0)]), ref12, TOL_SUM, wn)
                j_lo, j_hi = windows[cl]
                te = thr * edges
                hb, hb_ab = window_cells(x, te, j_lo, j_hi)
                mb, mb_ab = window_cells(x.max(axis=1), te, j_lo, j_hi)
                chk.exact("rebuild: stored cells hb, mb and the counts above them",
                          np.concatenate([hb, [hb_ab], mb, [mb_ab]]),
                          np.concatenate([Z[f"{name}__hb"][a, ti], [Z[f"{name}__hb_above"][a, ti]],
                                          Z[f"{name}__mb"][a, ti], [Z[f"{name}__mb_above"][a, ti]]]).astype(np.int64),
                          wn)


def set_mixture(chk, conf, Z, laws, mc, e32, log_e, cal_rebuilt, widths):
    """c(t): exact where the calibration ensemble was rebuilt, a bracket from the stored histograms
    for every configuration."""
    tag = tag_of(conf)
    for cl in CLASSES:
        rn = MIX_RULE[cl]
        run_c = np.asarray(Z[f"{rn}__base_factor"], dtype=float)
        H = Z[f"class_{cl}__hcal"].astype(np.int64).sum(axis=0)
        lo_c, hi_c, tgt_h = mixture_bracket(H, log_e, mc.s1, laws.rho_dir[cl], e32.mix_c_lo, e32.mix_c_hi,
                                            BRACKET_STEPS)
        inside = (run_c >= lo_c * (1 - 1e-9)) & (run_c <= hi_c * (1 + 1e-9))
        bad_t = [i for i in range(len(run_c)) if not inside[i]]
        chk.flag("laws: c(t) of both mixq rules inside the bracket from the stored calibration histograms",
                 not bad_t and run_c[0] == 1.0,
                 f"{tag} {rn}" + (f" t index {bad_t[0]}: run {run_c[bad_t[0]]:.10g}, bracket "
                                  f"{lo_c[bad_t[0]]:.10g} .. {hi_c[bad_t[0]]:.10g}" if bad_t else ""))
        widths.append(float(np.max(hi_c / lo_c - 1.0)))
        if cl in cal_rebuilt:
            c_ex, tgt = cal_rebuilt[cl]
            chk.rel("laws: c(t) of both mixq rules from the exact empirical G0 (rebuilt calibration ensemble)",
                    c_ex, run_c, TOL_MIX, f"{tag} {rn}")
            laws.mix[cl] = c_ex
            laws.mix_target[cl] = tgt
            chk.rel("laws: G0(1) of the stored histograms equals that of the rebuilt pool", tgt_h, tgt, 1e-12,
                    f"{tag} {cl}")
        else:
            laws.mix[cl] = run_c            # checked by the bracket; used for nothing else
            laws.mix_target[cl] = tgt_h
        lo, hi = e32.mix_c_lo, e32.mix_c_hi
        laws.mix_at_bound[cl] = ((laws.mix[cl] >= hi * (1 - 1e-9)) | (laws.mix[cl] <= lo * (1 + 1e-9))).astype(int)


def check_laws(chk, conf, Z, laws, tabs, rules, tg, mc, e32, N, K):
    """Part 2 for one configuration: time factors against the records and fpr.csv, laws.csv."""
    tag = tag_of(conf)
    T = len(tg)
    n_eval = e32.n_eval
    fpr_rows = {(r["rule"], tkey(r["t_rel"])): r for r in tabs.of("fpr", conf)}
    for name, ro, kc, kind in rules:
        b = laws.base(ro, kc, kind)
        rb = np.asarray(Z[f"{name}__base_factor"], dtype=float)
        if kind in ("band", "probe"):
            chk.rel("laws: rho(t) of every band and probe rule against the records (base_factor)", b, rb,
                    TOL_LAW, f"{tag} {name}")
        for ti, t in enumerate(tg):
            r = fpr_rows.get((name, tkey(t)))
            if r is None:
                continue
            chk.rel("fpr.csv: base_factor equals the records", fnum(r["base_factor"]), rb[ti], TOL_REC,
                    f"{tag} {name} t/t0={t:g}")
    # laws.csv
    law_rows = tabs.of("laws", conf)
    by_rule = {(r["rule"], tkey(r["t_rel"])): r for r in law_rows if not is_ref_row(r)}
    by_t = {tkey(r["t_rel"]): r for r in law_rows if is_ref_row(r)}
    ddofs = set()
    for ti, t in enumerate(tg):
        r = by_t.get(tkey(t))
        if r is None:
            continue
        w = f"{tag} t/t0={t:g}"
        chk.rel("laws.csv: es2_quadrature (model.ref_scale_moments)", fnum(r["es2_quadrature"]), laws.es2_q[ti],
                TOL_LAW, w)
        chk.rel("laws.csv: es2_mc_K* (Monte Carlo of the protocol, exact reproduction)",
                [fnum(r.get(f"es2_mc_K{k}")) for k in KS], mc.es2[ti], TOL_LAW, w)
        se = np.array([fnum(r.get(f"es2_mc_se_K{k}")) for k in KS])
        if ti == 0 or not np.all(mc.se[0][ti] > 0):
            chk.rel("laws.csv: es2_mc_se_K* (ddof 0 or 1)", se, mc.se[0][ti], TOL_LAW, w)
        else:
            d0 = float(np.max(reldev(se, mc.se[0][ti])))
            d1 = float(np.max(reldev(se, mc.se[1][ti])))
            dd = 0 if d0 <= d1 else 1
            ddofs.add(dd)
            chk.rel("laws.csv: es2_mc_se_K* (ddof 0 or 1)", se, mc.se[dd][ti], TOL_LAW, w)
        for cl in CLASSES:
            rn = MIX_RULE[cl]
            chk.rel("laws.csv: mix_factor_* equals base_factor of the mixq rule (records)",
                    fnum(r.get(f"mix_factor_{rn}")), float(Z[f"{rn}__base_factor"][ti]), TOL_REC, w)
            chk.rel("laws.csv: mix_target_* = G0(1)", fnum(r.get(f"mix_target_{rn}")), laws.mix_target[cl],
                    1e-12, w)
            chk.flag("laws.csv: mix_at_bound_* (c at an end of the bisection range)",
                     int(fnum(r.get(f"mix_at_bound_{rn}"))) == int(laws.mix_at_bound[cl][ti]), f"{w} {rn}")
        chk.flag("laws.csv: reference-cell rows carry no sigma columns",
                 all(r.get(c_, "") == "" for c_ in ("sigma_law", "sigma_sim", "sigma_sim_se", "mean_sim",
                                                     "rel_err", "flag")), w)
    rels = []
    n_all = n_eval * N * K
    for name, ro, kc, kind in rules:
        if kind not in LAW_KINDS:
            continue
        S1 = Z[f"{name}__s1"].sum(axis=2)          # (n_eval, T), sums of u / b
        S2 = Z[f"{name}__s2"].sum(axis=2)
        scale_b = np.asarray(Z[f"{name}__base_factor"], dtype=float)     # spread of u = b spread of u / b
        mean = S1.sum(0) / n_all
        var = S2.sum(0) / n_all - mean ** 2
        sims = {0: scale_b * np.sqrt(np.maximum(var, 0.0)),
                1: scale_b * np.sqrt(np.maximum(var * n_all / (n_all - 1), 0.0))}
        # leave-one-array-out jackknife of the pooled spread
        nj = (n_eval - 1) * N * K
        mj = (S1.sum(0)[None, :] - S1) / nj
        sj = scale_b[None, :] * np.sqrt(np.maximum((S2.sum(0)[None, :] - S2) / nj - mj ** 2, 0.0))
        se_j = np.sqrt((n_eval - 1) / n_eval * ((sj - sj.mean(axis=0)) ** 2).sum(axis=0))
        sig_law = laws.sigma_law(ro, kc, kind)
        for ti, t in enumerate(tg):
            r = by_rule.get((name, tkey(t)))
            if r is None:
                continue
            w = f"{tag} {name} t/t0={t:g}"
            chk.rel("laws.csv: sigma_law of every band and probe rule (recomputed law)", fnum(r["sigma_law"]),
                    sig_law[ti], TOL_LAW, w)
            got = fnum(r["sigma_sim"])
            dd = 0 if reldev(got, sims[0][ti]) <= reldev(got, sims[1][ti]) else 1
            ddofs.add(10 + dd)
            chk.rel("laws.csv: sigma_sim and mean_sim from the stored sums", [got, fnum(r["mean_sim"])],
                    [sims[dd][ti], scale_b[ti] * mean[ti]], 1e-9, w)
            chk.rel("laws.csv: sigma_sim_se (array jackknife)", fnum(r["sigma_sim_se"]), se_j[ti], 1e-6, w)
            rel = sig_law[ti] / sims[dd][ti] - 1.0
            rels.append(rel)
            chk.rel("laws.csv: rel_err = sigma_law / sigma_sim - 1", fnum(r["rel_err"]), rel, 1e-7, w)
            chk.flag("laws.csv: flag LAW where |rel_err| > 5 %", (r["flag"] == "LAW") == (abs(rel) > LAW_FLAG), w)
            es2cols = [c_ for c_ in r if c_.startswith("es2_") or c_.startswith("mix_")]
            chk.flag("laws.csv: rule rows carry no es2 or mix columns", all(r[c_] == "" for c_ in es2cols), w)
    return rels, ddofs


# ----------------------------------------------------------------------------------------
# part 4: records
# ----------------------------------------------------------------------------------------
def regen_weights(seed_index, n_cal, n_eval, B, order, e32):
    rng = np.random.default_rng(np.random.SeedSequence([e32.seed_base, e32.branch_bootstrap, seed_index]))
    wc = np.empty((B, n_cal), dtype=np.int64)
    we = np.empty((B, n_eval), dtype=np.int64)
    if order == "per replicate":
        for b in range(B):
            wc[b] = np.bincount(rng.integers(0, n_cal, n_cal), minlength=n_cal)
            we[b] = np.bincount(rng.integers(0, n_eval, n_eval), minlength=n_eval)
    else:
        for b in range(B):
            wc[b] = np.bincount(rng.integers(0, n_cal, n_cal), minlength=n_cal)
        for b in range(B):
            we[b] = np.bincount(rng.integers(0, n_eval, n_eval), minlength=n_eval)
    return wc, we


def check_records(chk, conf, list_index, Z, tabs, rules, tg, e31, e32, N, K, log_e, edges, theta_mine,
                  hcal_mine, readings_used, pstore):
    tag = tag_of(conf)
    T = len(tg)
    n_cal, n_eval, B = e32.n_cal, e32.n_eval, e31.n_boot
    level = 1.0 - FPR0
    ci = e31.ci_level
    den = {"fpr": float(N * K), "alarm": float(N)}
    mid = e31.hist_bins // 2
    names = [r[0] for r in rules]
    class_of = {r[0]: CLASS_OF_KIND[r[3]] for r in rules}

    # ---- file layout
    shapes = {"t_rel": (T,), "scales": (n_eval, T, len(KS)), "w_cal": (B, n_cal), "w_eval": (B, n_eval),
              "log_edges": (len(log_e),)}
    for name in names:
        for f in ("cnt", "s1", "s2"):
            shapes[f"{name}__{f}"] = (n_eval, T, K)
        for f in ("any", "hb_above", "mb_above"):
            shapes[f"{name}__{f}"] = (n_eval, T)
        for met in METRICS:
            shapes[f"{name}__{met}_boot"] = (B, T)
            shapes[f"{name}__{met}_jk_cal"] = (n_cal, T)
            shapes[f"{name}__{met}_jk_eval"] = (n_eval, T)
        shapes[f"{name}__theta"] = ()
        shapes[f"{name}__base_factor"] = (T,)
    for cl in CLASSES:
        shapes[f"class_{cl}__hcal"] = (n_cal, len(log_e) + 1)
        shapes[f"class_{cl}__q_star"] = (B,)
        shapes[f"class_{cl}__q_jk"] = (n_cal,)
        shapes[f"class_{cl}__window"] = (2,)
    bad = [k for k, s in shapes.items() if k not in Z or np.shape(Z[k]) != s]
    for name in names:
        cl = class_of[name]
        if f"class_{cl}__window" in Z:
            j_lo, j_hi = (int(v) for v in Z[f"class_{cl}__window"])
            for f in ("hb", "mb"):
                if np.shape(Z.get(f"{name}__{f}")) != (n_eval, T, j_hi - j_lo + 2):
                    bad.append(f"{name}__{f}")
    chk.flag("records: keys and shapes of the plan's sizes", not bad, f"{tag}: {', '.join(bad[:4])}")
    if bad:
        return None
    chk.rel("records: t_rel equal the time grid of the plan", Z["t_rel"], np.array(tg), TOL_REC, tag)
    chk.rel("records: log_edges equal the E3.1 cells (log of edges_of)", Z["log_edges"], log_e, TOL_REC, tag)
    chk.exact("records: scales at t0 equal 1", Z["scales"][:, 0, :], np.ones((n_eval, len(KS))), tag)

    # ---- theta per class
    cal_rows = {r["class"]: r for r in tabs.of("calibration", conf)}
    fpr_rows = {(r["rule"], tkey(r["t_rel"])): r for r in tabs.of("fpr", conf)}
    th = {}
    for cl in CLASSES:
        th[cl] = float(Z[f"{DIRECT_RULE[cl]}__theta"])
        for name in names:
            if class_of[name] == cl:
                chk.rel("records: one theta per class (every rule of the class)", float(Z[f"{name}__theta"]),
                        th[cl], 0.0, f"{tag} {name}")
        if theta_mine is not None:
            chk.rel("rebuild: theta of both classes from every calibration array (numpy quantile, linear)",
                    theta_mine[cl], th[cl], TOL_REC, f"{tag} {cl}")
            chk.exact("rebuild: calibration histograms of both classes and every calibration array",
                      hcal_mine[cl], Z[f"class_{cl}__hcal"].astype(np.int64), f"{tag} {cl}")
        h = Z[f"class_{cl}__hcal"].astype(np.int64)
        chk.exact("records: calibration histograms hold N K values per array", h.sum(axis=1),
                  np.full(n_cal, N * K), f"{tag} {cl}")
        n_pool = n_cal * N * K
        above = int(h.sum(axis=0)[mid + 1:].sum())
        want = n_pool - int(math.floor(level * (n_pool - 1))) - 1             # without equal values at the quantile
        if above < want and cl == "plain":
            v = quantile_tie.pooled(conf[0], int(conf[1]), int(conf[2]))
            theta = float(np.quantile(v, level))
            want = int((v > theta).sum())
            chk.note("(note) equal values at the quantile", f"{tag} {cl}: {int((v == theta).sum())} values equal theta, {want} above it")
        chk.exact("records: theta is the linear (1 - FPR0) quantile: values above it in the histograms",
                  above, want, f"{tag} {cl}")

    # ---- bootstrap weights
    found = None
    idx_of = {"grid index": grid_index(conf), "list index": list_index}
    cands = [(i, o) for i in idx_of for o in ("per replicate", "blocked")]
    prev = [x for x in readings_used if x]
    cands = prev + [x for x in cands if x not in prev]       # a reading found before is tried first
    for idx_name, order in cands:
        wc, we = regen_weights(idx_of[idx_name], n_cal, n_eval, B, order, e32)
        if np.array_equal(wc, Z["w_cal"].astype(np.int64)) and np.array_equal(we, Z["w_eval"].astype(np.int64)):
            found = (idx_name, order)
            break
    if found is None:
        wc, we = regen_weights(idx_of[cands[0][0]], n_cal, n_eval, B, cands[0][1], e32)
    readings_used.add(found)
    chk.exact("records: bootstrap weights regenerated (both stages)",
              np.concatenate([wc.ravel(), we.ravel()]),
              np.concatenate([Z["w_cal"].astype(np.int64).ravel(), Z["w_eval"].astype(np.int64).ravel()]), tag)
    wef = we.astype(np.float64)

    # ---- stage 1 per class, window, calibration.csv
    qst, qjk = {}, {}
    for cl in CLASSES:
        h = Z[f"class_{cl}__hcal"].astype(np.float64)
        Hb = wc.astype(np.float64) @ h
        qst[cl] = np.array([quantile_from_hist(Hb[b], log_e, level) for b in range(B)])
        tot = h.sum(axis=0)
        qjk[cl] = np.array([quantile_from_hist(tot - h[j], log_e, level) for j in range(n_cal)])
        chk.rel("records: q* and the calibration-jackknife quantiles from the stored histograms",
                np.concatenate([qst[cl], qjk[cl]]),
                np.concatenate([Z[f"class_{cl}__q_star"], Z[f"class_{cl}__q_jk"]]), TOL_REC, f"{tag} {cl}")
        qa = np.concatenate([qst[cl], qjk[cl]])
        win = window_rule(qa, log_e, e31.window_lo, e31.window_hi)
        chk.exact("records: stored-cell window per class (E3.1 / E9 rule on q* and q_jk)", np.array(win),
                  Z[f"class_{cl}__window"].astype(np.int64), f"{tag} {cl}")
        j_lo, j_hi = (int(x) for x in Z[f"class_{cl}__window"])
        chk.flag("records: every threshold factor used inside the stored cells",
                 edges[j_lo - 1] < qa.min() and qa.max() <= edges[j_hi + 1], f"{tag} {cl}")
        r = cal_rows.get(cl)
        if r is not None:
            plo, phi = percentile_interval(qst[cl], ci)
            chk.rel("calibration.csv: theta, interval, factors used, window",
                    [fnum(r["theta"]), fnum(r["theta_ci_lo"]), fnum(r["theta_ci_hi"]), fnum(r["factor_used_lo"]),
                     fnum(r["factor_used_hi"]), fnum(r["window_q_lo"]), fnum(r["window_q_hi"])],
                    [th[cl], th[cl] * plo, th[cl] * phi, qa.min(), qa.max(), edges[j_lo - 1], edges[j_hi + 1]],
                    TOL_REC, f"{tag} {cl}")
            chk.flag("calibration.csv: n_cal", int(r["n_cal"]) == n_cal, f"{tag} {cl}")

    # ---- stage 2: cells exact, replicates and jackknives of every rule from the stored cells
    est, jke = {}, {}
    for name in names:
        cl = class_of[name]
        j_lo, j_hi = (int(x) for x in Z[f"class_{cl}__window"])
        k1 = mid + 1 - j_lo
        for met in METRICS:
            h = {"fpr": "hb", "alarm": "mb"}[met]
            cells = Z[f"{name}__{h}"].astype(np.int64)
            above = Z[f"{name}__{h}_above"].astype(np.int64)
            fixed = (Z[f"{name}__cnt"].astype(np.int64).sum(axis=-1) if met == "fpr"
                     else Z[f"{name}__any"].astype(np.int64))
            w = f"{tag} {name} {met}"
            chk.exact("records: stored cells give exactly the exceedances at the rule's threshold (R2 type)",
                      above + cells[..., k1:].sum(axis=-1), fixed, w)
            k = (name, met)
            est[k] = fixed.sum(0) / (n_eval * den[met])
            ctw = window_top(cells, above)
            boot = np.empty((B, T))
            inside = True
            for b0 in range(0, B, 250):
                b1 = min(B, b0 + 250)
                ex, ok_ = exceed_q(ctw, cells, log_e, j_lo, qst[cl][b0:b1])
                inside &= ok_
                boot[b0:b1] = np.einsum("ba,atb->bt", wef[b0:b1], ex) / (wef[b0:b1].sum(axis=1)[:, None] * den[met])
            exj, ok2 = exceed_q(ctw, cells, log_e, j_lo, qjk[cl])
            jkc = exj.sum(axis=0).T / (n_eval * den[met])
            jke[k] = (fixed.sum(0) - fixed) / ((n_eval - 1) * den[met])
            chk.flag("records: every threshold factor used inside the stored cells", inside and ok2, w)
            chk.rel("records: bootstrap replicates recomputed from the stored cells", boot, Z[f"{name}__{met}_boot"],
                    TOL_REC, w)
            chk.rel("records: calibration and evaluation jackknives recomputed",
                    np.concatenate([jkc.ravel(), jke[k].ravel()]),
                    np.concatenate([Z[f"{name}__{met}_jk_cal"].ravel(), Z[f"{name}__{met}_jk_eval"].ravel()]),
                    TOL_REC, w)
            boot_mine = boot
            if met == "fpr":
                for ti in range(T):
                    r = fpr_rows.get((name, tkey(tg[ti])))
                    if r is None:
                        continue
                    lo2, hi2 = bca_interval(boot_mine[:, ti], est[k][ti], [jkc[:, ti], jke[k][:, ti]], ci)
                    chk.rel("fpr.csv: BCa bounds of the rate from the replicates recomputed here",
                            [lo2, hi2], [fnum(r["fpr_lo"]), fnum(r["fpr_hi"])], 1e-10, f"{w} t/t0={tg[ti]:g}")

    # ---- at t0 the rules of a class coincide
    for cl in CLASSES:
        ref = DIRECT_RULE[cl]
        for name in names:
            if class_of[name] != cl or name == ref:
                continue
            for f in ("cnt", "any", "hb", "hb_above", "mb", "mb_above"):
                chk.exact("records: at t0 every rule of a class has the same counts and cells",
                          Z[f"{name}__{f}"][:, 0], Z[f"{ref}__{f}"][:, 0], f"{tag} {name} {f}")

    # ---- fpr.csv rows: point estimates, BCa and percentile intervals, spreads, descriptive columns
    sb = {(n_, m_): Z[f"{n_}__{m_}_boot"] for n_ in names for m_ in METRICS}
    sjc = {(n_, m_): Z[f"{n_}__{m_}_jk_cal"] for n_ in names for m_ in METRICS}
    sje = {(n_, m_): Z[f"{n_}__{m_}_jk_eval"] for n_ in names for m_ in METRICS}
    ucb, ucb2, lcb = {}, {}, {}
    for name, ro, kc, kind in rules:
        his, his2, los = [], [], []
        for ti, t in enumerate(tg):
            r = fpr_rows.get((name, tkey(t)))
            if r is None:
                continue
            w = f"{tag} {name} t/t0={t:g}"
            mine, ref = [], []
            for met in METRICS:
                k = (name, met)
                lo, hi = bca_interval(sb[k][:, ti], est[k][ti], [sjc[k][:, ti], sje[k][:, ti]], ci)
                plo, phi = percentile_interval(sb[k][:, ti], ci)
                mine += [est[k][ti], lo, hi, plo, phi]
                if met == "fpr":
                    his.append(hi)
                    his2.append(max(hi, phi))
                    los.append(lo)
                ref += [fnum(r[met]), fnum(r[f"{met}_lo"]), fnum(r[f"{met}_hi"]), fnum(r[f"{met}_pct_lo"]),
                        fnum(r[f"{met}_pct_hi"])]
            chk.rel("fpr.csv: rates, BCa and percentile intervals from the stored records", mine, ref, TOL_REC, w)
            sp = spreads(Z[f"{name}__cnt"][:, ti, :], Z[f"{name}__s1"][:, ti, :], Z[f"{name}__s2"][:, ti, :],
                         Z[f"{name}__any"][:, ti], N)
            keys = [c_ for c_ in sp if c_ != "frozen_array_part"]
            chk.rel("fpr.csv: spread columns (E3.1 spreads) from the stored records",
                    [sp[c_] for c_ in keys], [fnum(r[c_]) for c_ in keys], TOL_SPREAD, w)
            chk.scaled("fpr.csv: frozen_array_part (on the unit scale of a share)", sp["frozen_array_part"],
                       fnum(r["frozen_array_part"]), TOL_SPREAD, w, scale=1.0)
            meta_ok = (r["encoding"] == ENC and r["readout"] == ro and int(r["ref_cells"]) == kc
                       and r["kind"] == kind and int(r["n_cal"]) == n_cal and int(r["n_eval"]) == n_eval)
            chk.flag("fpr.csv: descriptive columns (encoding, readout, cells, kind, sizes)", meta_ok, w)
            chk.rel("fpr.csv: theta equals the records", fnum(r["theta"]), th[class_of[name]], TOL_REC, w)
        ucb[name] = max(his) if his else math.nan
        ucb2[name] = max(his2) if his2 else math.nan
        lcb[name] = min(los) if los else math.nan

    # ---- contrasts.csv
    con = tabs.of("contrasts", conf)
    ti_of = {tkey(t): i for i, t in enumerate(tg)}
    pvals = {}
    for r in con:
        ti = ti_of.get(tkey(r["t_rel"]))
        A, Bk = (r["rule"], r["metric"]), (r["base"], r["metric"])
        if ti is None or A not in sb or Bk not in sb:
            chk.flag("contrasts.csv: rows refer to known rules, metrics and times", False, str(r)[:80])
            continue
        d = float(est[A][ti] - est[Bk][ti])
        dboot = sb[A][:, ti] - sb[Bk][:, ti]
        lo, hi = bca_interval(dboot, d, [sjc[A][:, ti] - sjc[Bk][:, ti], sje[A][:, ti] - sje[Bk][:, ti]], ci)
        pc = bca_p_all(dboot, d, [sjc[A][:, ti] - sjc[Bk][:, ti], sje[A][:, ti] - sje[Bk][:, ti]])
        w = f"{tag} {r['rule']}-{r['base']} {r['metric']} t/t0={fnum(r['t_rel']):g}"
        chk.rel("contrasts.csv: a, b, diff from the stored counts", [fnum(r["a"]), fnum(r["b"]), fnum(r["diff"])],
                [est[A][ti], est[Bk][ti], d], TOL_REC, w)
        scale = max(abs(est[A][ti]), abs(est[Bk][ti]), 1e-300)
        dl = abs(lo - fnum(r["diff_lo"])) / max(abs(lo), abs(fnum(r["diff_lo"])), 1e-3 * scale)
        dh = abs(hi - fnum(r["diff_hi"])) / max(abs(hi), abs(fnum(r["diff_hi"])), 1e-3 * scale)
        chk.dev("contrasts.csv: BCa interval of the difference from the shared replicates and jackknives",
                max(dl, dh), TOL_REC, w, f"{lo:.12g}, {hi:.12g} vs {r['diff_lo']}, {r['diff_hi']}")
        pstore.append((pc, fnum(r.get("p_bca")), w))
        pvals[(r["rule"], r["base"], r["metric"], ti)] = (pc, d, lo, hi, est[A][ti], est[Bk][ti])
    return dict(est=est, ucb=ucb, ucb2=ucb2, lcb=lcb, pvals=pvals)


def settle_p(chk, pstore):
    """p_bca of every contrast row, with the first reading of P_READINGS that reproduces every row."""
    ok_names = [name for name, *_ in P_READINGS
                if pstore and all(float(reldev(pc[name], run)) <= TOL_REC for pc, run, _ in pstore)]
    chosen = ok_names[0] if ok_names else P_READINGS[0][0]
    for pc, run, w in pstore:
        chk.rel("contrasts.csv: p_bca, two-sided p from inverting the BCa interval at 0, at least 1/B",
                run, pc[chosen], TOL_REC, w)
    others = [name for name, *_ in P_READINGS if name != chosen]
    agree = [name for name in others if name in ok_names]
    chk.note("(info) p_bca: bootstrap level of 0 in the inversion",
             f"{chosen}" + ("" if ok_names else " (no reading reproduces every row)")
             + (f"; also reproduced by: {', '.join(agree)}" if agree else "; the other readings differ on this run"))
    return chosen


# ----------------------------------------------------------------------------------------
# primary claims, coverage, run log
# ----------------------------------------------------------------------------------------
PRIMARY_COLS = ("p_bca", "p_holm", "largest_upper_bound_over_t", "largest_upper_bound_bca_or_percentile",
                "smallest_lower_bound_over_t", "within_budget", "within_budget_and_not_below")


def truth(x):
    return str(x).strip().lower() in ("1", "true", "yes", "1.0")


def check_primary(chk, tabs, outs, tg, e31, e32, p_reading):
    pc = tuple(PROTOCOL_E32["primary_conf"])
    conf = (float(pc[0]), int(pc[1]), int(pc[2]))
    if conf not in outs:
        chk.note("(note) primary claims", f"configuration sigma_nu {pc[0]}, m {pc[1]}, c {pc[2]} not in this run"
                 + ("; primary.csv present" if tabs.has_primary else "; no primary.csv"))
        if tabs.has_primary:
            chk.flag("primary.csv: no rows when the primary configuration is not in the run",
                     len(tabs.raw["primary"]) == 0)
        return
    o = outs[conf]
    ti = len(tg) - 1
    rules = PROTOCOL_E32["primary_rules"]
    vals = [o["pvals"].get((rn, "band_ratio", "fpr", ti)) for rn in rules]
    if any(v is None for v in vals) or not tabs.has_primary:
        chk.flag("primary.csv: present with the four primary claims", False,
                 "missing contrasts" if any(v is None for v in vals) else "no primary.csv")
        return
    ps = [v[0][p_reading] for v in vals]
    adj = holm(ps)
    rows = {r.get("rule"): r for r in tabs.raw["primary"]}
    cols = list(tabs.raw["primary"][0].keys()) if tabs.raw["primary"] else []
    missing = [c_ for c_ in ("rule",) + PRIMARY_COLS if c_ not in cols]
    chk.flag("primary.csv: columns of the protocol (rule, p_bca, p_holm, bounds over t, budget flags)", not missing,
             f"missing {missing}; columns {cols}")
    chk.note("(info) primary.csv columns", ", ".join(cols))
    budget, fpr_lo = e31.fpr_budget_ucb, e32.fpr_lo
    for rn, v, p_, a in zip(rules, vals, ps, adj):
        r = rows.get(rn)
        if r is None:
            chk.flag("primary.csv: rows of the four primary rules", False, rn)
            continue
        _, d, lo, hi, ea, eb = v
        w = f"{rn} vs band_ratio, fpr, t/t0={tg[ti]:g}"
        within = o["ucb"][rn] <= budget
        exp = {"p_bca": p_, "p_holm": a, "largest_upper_bound_over_t": o["ucb"][rn],
               "largest_upper_bound_bca_or_percentile": o["ucb2"][rn], "smallest_lower_bound_over_t": o["lcb"][rn]}
        for c_, val in exp.items():
            if c_ in r:
                chk.rel(f"primary.csv: {c_} recomputed", fnum(r[c_]), val, TOL_REC, w)
        if "within_budget" in r:
            chk.flag("primary.csv: within_budget (largest BCa upper bound over t <= budget)",
                     truth(r["within_budget"]) == within, f"{w}: {r['within_budget']} vs {within}")
        if "within_budget_and_not_below" in r:
            nb = within and o["lcb"][rn] >= fpr_lo
            chk.flag("primary.csv: within_budget_and_not_below (and smallest BCa lower bound over t >= fpr_lo)",
                     truth(r["within_budget_and_not_below"]) == nb, f"{w}: {r['within_budget_and_not_below']} vs {nb}")
        other = {"diff": d, "a": ea, "b": eb, "diff_lo": lo, "diff_hi": hi}
        for c_, val in other.items():
            if c_ in r and r[c_] != "":
                chk.rel("primary.csv: difference and its interval equal the recomputed contrast", fnum(r[c_]), val,
                        TOL_REC if c_ in ("diff", "a", "b") else 1e-9, f"{w} {c_}")
        if "base" in r or "metric" in r or "t_rel" in r:
            chk.flag("primary.csv: base band_ratio, metric fpr, last time point",
                     r.get("base", "band_ratio") == "band_ratio" and r.get("metric", "fpr") == "fpr"
                     and ("t_rel" not in r or tkey(r["t_rel"]) == tkey(tg[ti])), w)


def find_log(run, stamp):
    out_root = run.resolve().parent
    root = out_root.parent.parent if out_root.parent.name.lower() == "results" else out_root.parent
    return root / "logs" / "E3.2" / f"E3.2_{stamp}.log"


def check_coverage_and_log(chk, tabs, outs, confs, rules, tg, e31, e32, all_rels, log_path):
    # coverage at t0: one interval per class and configuration
    t0 = [r for r in tabs.raw["fpr"] if float(r["t_rel"]) == 1.0 and r["rule"] in DIRECT_RULE.values()]
    n = len(t0)
    above = sum(fnum(r["fpr_lo"]) > FPR0 for r in t0)
    below = sum(fnum(r["fpr_hi"]) < FPR0 for r in t0)
    pa, pb = binom_tail(above, n, (1 - e31.ci_level) / 2), binom_tail(below, n, (1 - e31.ci_level) / 2)
    chk.exact("coverage at t0: one interval per class and configuration", np.array(n), np.array(2 * len(confs)))
    chk.note("(info) coverage at t0 (target exactly FPR0)",
             f"{above} of {n} intervals above it (P(X >= {above}) = {pa:.3f}), {below} below it (P = {pb:.3f})")
    # budget per rule
    names = [r[0] for r in rules]
    budget = {}
    for rn in names:
        ok = [cf for cf in confs if cf in outs and outs[cf]["ucb"].get(rn, math.inf) <= e31.fpr_budget_ucb]
        budget[rn] = ok
    a = np.abs(np.array(all_rels)) if all_rels else np.zeros(0)
    if not log_path.exists():
        chk.note("(note) run log", f"{relpath(log_path)} not found; the log lines are not compared")
        return budget
    text = log_path.read_text(encoding="utf-8")
    m = re.findall(r"coverage at t0 \(every class and configuration; target exactly ([0-9.]+)\): (\d+) of (\d+) "
                   r"intervals above it \(P\(X >= (\d+)\) = ([0-9.]+)\), (\d+) below it \(P = ([0-9.]+)\)", text)
    if m:
        g = m[-1]
        chk.flag("run log: coverage at t0 (counts and binomial tails) recomputed",
                 int(g[1]) == above and int(g[2]) == n and int(g[3]) == above and int(g[5]) == below
                 and abs(float(g[4]) - pa) <= 5.01e-4 and abs(float(g[6]) - pb) <= 5.01e-4
                 and abs(float(g[0]) - FPR0) <= 5e-4,
                 f"log {g}, recomputed {above}/{n}/{below} {pa:.3f} {pb:.3f}")
    else:
        chk.flag("run log: coverage at t0 (counts and binomial tails) recomputed", False, "line not found")
    lo_readings = set()
    for rn in names:
        mm = re.findall(rf"budget criterion, {re.escape(rn)} \(largest two-stage upper bound over t <= ([0-9.]+)\): "
                        r"(\d+) of (\d+) configurations; by sigma_nu ([^;\n]*); (\d+) with the larger of the BCa and "
                        r"percentile bounds; (\d+) of them with a lower bound below ([0-9.]+)", text)
        if not mm:
            chk.flag("run log: budget criterion per rule (count, per sigma_nu, larger bound, lower bound) recomputed",
                     False, f"{rn}: line not found")
            continue
        g = mm[-1]
        per = dict((float(x.split(":")[0]), int(x.split(":")[1])) for x in g[3].split(",") if ":" in x)
        mine_per = {s: sum(1 for cf in budget[rn] if cf[0] == s) for s in SIGMA_GRID}
        within2 = [cf for cf in budget[rn] if outs[cf]["ucb2"][rn] <= e31.fpr_budget_ucb]
        # "of them": the configurations within budget (BCa bound) or those within with the larger bound
        below_a = sum(1 for cf in budget[rn] if outs[cf]["lcb"][rn] < e32.fpr_lo)
        below_b = sum(1 for cf in within2 if outs[cf]["lcb"][rn] < e32.fpr_lo)
        ok_lo = int(g[5]) in (below_a, below_b)
        if int(g[5]) == below_a:
            lo_readings.add("within budget (BCa bound)")
        if int(g[5]) == below_b:
            lo_readings.add("within budget with the larger bound")
        chk.flag("run log: budget criterion per rule (count, per sigma_nu, larger bound, lower bound) recomputed",
                 int(g[1]) == len(budget[rn]) and int(g[2]) == len(confs) and per == mine_per
                 and abs(float(g[0]) - e31.fpr_budget_ucb) < 1e-12 and int(g[4]) == len(within2) and ok_lo
                 and abs(float(g[6]) - e32.fpr_lo) < 1e-12,
                 f"{rn}: log {g[1]} of {g[2]} ({g[3]}); {g[4]}; {g[5]}, recomputed {len(budget[rn])} ({mine_per}); "
                 f"{len(within2)}; {below_a} or {below_b}")
    chk.note("(info) run log: the lower-bound count refers to", " or ".join(sorted(lo_readings)) or "not compared")
    mm = re.findall(r"law check: \|sigma_law / sigma_sim - 1\| median ([0-9.]+), max ([0-9.]+); (\d+) of (\d+) rows "
                    r"above ([0-9.]+)", text)
    if mm and a.size:
        g = mm[-1]
        chk.flag("run log: law-check summary (median, max, rows above 5 %) recomputed",
                 abs(float(g[0]) - np.median(a)) <= TOL_LOG and abs(float(g[1]) - a.max()) <= TOL_LOG
                 and int(g[2]) == int(np.count_nonzero(a > LAW_FLAG)) and int(g[3]) == a.size,
                 f"log {g}, recomputed {np.median(a):.4f}/{a.max():.4f}/{int(np.count_nonzero(a > LAW_FLAG))}/{a.size}")
    else:
        chk.flag("run log: law-check summary (median, max, rows above 5 %) recomputed", False, "line not found")
    for cf in confs:
        if cf not in outs:
            continue
        tag = tag_of(cf)
        mm = re.findall(rf"config {re.escape(tag)}: largest upper bound of the false-alarm rate: (.*?); cells exact",
                        text)
        if not mm:
            chk.flag("run log: largest upper bound per rule and configuration", False, f"{tag}: line not found")
            continue
        got = dict((x.split()[0], float(x.split()[1])) for x in mm[-1].split(", "))
        ok = set(got) == set(names) and all(abs(got[rn] - outs[cf]["ucb"][rn]) <= TOL_LOG for rn in names)
        chk.flag("run log: largest upper bound per rule and configuration", ok, tag)
    return budget


# ----------------------------------------------------------------------------------------
# part 5: R0 type against E3.1 counts
# ----------------------------------------------------------------------------------------
def find_e31_run(e31, e32, smoke, tg):
    cands = []
    root = REPO / "results" / "E3.1"
    if not smoke and E31_FORMAL.exists():
        cands.append(E31_FORMAL)
    if root.exists():
        cands += [p for p in sorted(root.iterdir()) if p.is_dir() and p not in cands]
    for p in cands:
        cfgp = p / "config.json"
        if not cfgp.exists() or not (p / "counts").exists():
            continue
        try:
            q = json.loads(cfgp.read_text(encoding="utf-8"))["config"]
        except (KeyError, ValueError):
            continue
        same = (q.get("n_mvm") == e31.n_mvm and q.get("n_cal") == e32.n_cal and q.get("n_eval", 0) >= e32.n_eval
                and all(q.get(k) == getattr(e31, k) for k in ("branch_cal_device", "branch_cal_inputs",
                                                               "branch_eval_device", "branch_eval_inputs")))
        if same:
            return p
    return None


def check_r0(chk, run_e31, Zs, confs, tg, e32):
    n = e32.n_eval
    done = 0
    for cf in confs:
        Z = Zs.get(cf)
        if Z is None:
            continue
        p = run_e31 / "counts" / f"{tag_of(cf)}.npz"
        if not p.exists():
            chk.note(f"(note) R0 type, {tag_of(cf)}", f"{relpath(p)} not present")
            continue
        E = np.load(p)
        w = tag_of(cf)
        if E["cnt"].shape[0] < n or not np.array_equal(np.asarray(E["t_rel"], float), np.array(tg)):
            chk.note(f"(note) R0 type, {w}", "E3.1 counts with fewer arrays or another time grid")
            continue
        chk.exact("R0 type: band_ratio counts per array, group and t equal E3.1", Z["cnt"].astype(np.int64),
                  E["cnt"][:n].astype(np.int64), w)
        chk.exact("R0 type: band_ratio alarmed inferences equal E3.1", Z["any"].astype(np.int64),
                  E["anyc"][:n].astype(np.int64), w)
        chk.rel("R0 type: theta0 and the band equal E3.1",
                np.concatenate([[float(Z["theta"])], float(Z["theta"]) * np.asarray(Z["base_factor"])]),
                np.concatenate([[float(E["theta0"])], E["f_band"]]), TOL_REC, w)
        done += 1
    return done


# ----------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="E3.2 R3 independent check of one run directory.")
    ap.add_argument("--run", required=True, help="run directory, e.g. results/E3.2/<runstamp>")
    ap.add_argument("--n-eval", type=int, default=10,
                    help="evaluation arrays rebuilt at every t per rebuilt configuration (default 10)")
    ap.add_argument("--confs", default=None,
                    help="configurations rebuilt from the seeds, 'sigma,m,c;...' (default: R3_CONFS in the run)")
    ap.add_argument("--rebuild-cal-all", action="store_true",
                    help="rebuild the calibration ensemble (theta, histograms, exact c(t)) of every configuration")
    ap.add_argument("--e31-run", default=None, help="E3.1 run with counts files for R0 (default: searched)")
    ap.add_argument("--log", default=None, help="run log (default: logs/E3.2/E3.2_<runstamp>.log of the run)")
    args = ap.parse_args(argv)

    run = Path(args.run).resolve()
    cj = json.loads((run / "config.json").read_text(encoding="utf-8"))
    plan = cj.get("plan", {})
    smoke = bool(plan.get("smoke", False))
    e31 = from_plan(E31Config, plan["e31"])
    e32 = from_plan(E32Config, plan["e32"])
    tg = [float(t) for t in plan["t_grid"]]
    confs = [(float(s), int(m), int(c)) for s, m, c in plan["configurations"]]
    rules = [tuple(r) for r in plan["rules"]]
    cfg, e3 = E1Config(), E3Config()
    p = physics_params(cfg)
    N = e31.n_mvm
    out_lines = []

    def say(line, keep=False):
        print(line, flush=True)
        if keep:
            out_lines.append(line)

    if args.confs:
        r3 = [tuple(float(x) if i == 0 else int(x) for i, x in enumerate(s.split(","))) for s in args.confs.split(";")]
    else:
        r3 = [cf for cf in R3_CONFS if cf in confs]
    r3 = [cf for cf in r3 if cf in confs]
    say(f"# E3.2 R3 independent check of {relpath(run)} (runstamp {cj.get('runstamp', run.name)}, smoke={smoke}; "
        f"{len(confs)} configurations, {len(rules)} rules, {len(tg)} time points)", keep=True)
    chk = Checker()
    check_plan(chk, cj, plan, smoke)
    check_hashes(chk, cj)
    tabs = Tabs(run)
    chk.flag("files: every output file present", not tabs.missing, ", ".join(tabs.missing))
    pconf = tuple(PROTOCOL_E32["primary_conf"])
    primary_present = (float(pconf[0]), int(pconf[1]), int(pconf[2])) in confs
    chk.flag("files: primary.csv present exactly when the primary configuration is in the run",
             tabs.has_primary == primary_present or (tabs.has_primary and not tabs.raw["primary"]))
    check_partials(chk, run, tabs, confs)
    check_rowsets(chk, tabs, confs, tg, rules, primary_present)

    edges = edges_of(e31)
    log_e = np.log(edges)
    mcs = {}
    outs, r0_rec, all_rels, ddofs, wreadings, widths, pstore = {}, {}, [], set(), set(), [], []
    for ci_, conf in enumerate(confs):
        sig, m, c = conf
        K = cfg.C // m
        tag = tag_of(conf)
        si = SIGMA_GRID.index(sig)
        if si not in mcs:
            mcs[si] = RefMC(si, sig, tg, cfg, e32)
            say(f"# reference-cell Monte Carlo for sigma_nu {sig:g} done")
        mc = mcs[si]
        rec_path = run / "records" / f"{tag}.npz"
        if not rec_path.exists():
            continue
        Z = dict(np.load(rec_path))
        laws = Laws(conf, tg, p, mc)
        theta_mine = hcal_mine = None
        cal_rebuilt = {}
        if conf in r3 or args.rebuild_cal_all:
            theta_mine, hcal_mine, pools = calibration_pass(conf, cfg, e3, e31, e32, N, edges)
            for cl in CLASSES:
                cal_rebuilt[cl] = mixture_exact(pools[cl], mc.s1, laws.rho_dir[cl], e32.mix_c_lo, e32.mix_c_hi,
                                                e32.mix_steps)
            del pools
            say(f"# {tag}: {e32.n_cal} calibration arrays rebuilt at t0")
        set_mixture(chk, conf, Z, laws, mc, e32, log_e, cal_rebuilt, widths)
        if conf in r3:
            n_chk = min(args.n_eval, e32.n_eval)
            rebuild_eval(chk, conf, Z, laws, theta_mine, cfg, e3, e31, e32, N, tg, rules, edges, n_chk)
            say(f"# {tag}: {n_chk} of {e32.n_eval} evaluation arrays rebuilt at every t; scales of all")
        rels, dd = check_laws(chk, conf, Z, laws, tabs, rules, tg, mc, e32, N, K)
        all_rels += rels
        ddofs |= dd
        o = check_records(chk, conf, ci_, Z, tabs, rules, tg, e31, e32, N, K, log_e, edges, theta_mine, hcal_mine,
                          wreadings, pstore)
        if o is not None:
            outs[conf] = o
        r0_rec[conf] = {"cnt": Z["band_ratio__cnt"], "any": Z["band_ratio__any"], "theta": Z["band_ratio__theta"],
                        "base_factor": Z["band_ratio__base_factor"]}
        del Z
        say(f"# {tag}: records checked")
    chk.note("(note) configurations rebuilt from the seeds",
             (", ".join(tag_of(cf) for cf in r3) or "none") +
             ("; the calibration ensemble of every configuration" if args.rebuild_cal_all else "") +
             f"; every calibration array at t0, the first {min(args.n_eval, e32.n_eval)} evaluation arrays at every t, "
             f"the ratio scales of all {e32.n_eval}")
    chk.note("(info) readings resolved on the records",
             "bootstrap seed and order: "
             + "; ".join(f"{a}, {b}" for a, b in sorted(x for x in wreadings if x)) +
             ("; none reproduces the weights" if None in wreadings else "")
             + "; standard errors with ddof " + "/".join(str(x) for x in sorted(d for d in ddofs if d < 10))
             + ", sigma_sim with ddof " + "/".join(str(x - 10) for x in sorted(d for d in ddofs if d >= 10)))
    chk.note("(info) bracket of c(t) from the stored histograms",
             f"largest relative width {max(widths):.1e}" if widths else "none")
    p_reading = settle_p(chk, pstore)
    check_primary(chk, tabs, outs, tg, e31, e32, p_reading)
    log_path = Path(args.log) if args.log else find_log(run, cj.get("runstamp", run.name))
    check_coverage_and_log(chk, tabs, outs, confs, rules, tg, e31, e32, all_rels, log_path)
    run_e31 = Path(args.e31_run).resolve() if args.e31_run else find_e31_run(e31, e32, smoke, tg)
    if run_e31 is None:
        chk.note("(note) R0 type against E3.1 counts", "no E3.1 run with the same ensembles, inferences and times")
    else:
        nd = check_r0(chk, run_e31, r0_rec, confs, tg, e32)
        chk.note("(note) R0 type against E3.1 counts", f"{relpath(run_e31)}: {nd} of {len(confs)} configurations")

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
