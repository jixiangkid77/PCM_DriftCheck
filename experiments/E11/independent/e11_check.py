#!/usr/bin/env python3
"""E11 check R3: an independent check of one E11 run.

Written from experiments/E11/E11_protocol.md, the plan (experiments/E11/E11_config.py, E9_config.py and
the run's config.json) and the modules the protocol names: the arrays, draws and residuals of
experiments/E9/E9_measured_statistics.py, the variance law of src/pcm_drift/measured_model.py, the
histogram, quantile, spread and interval helpers of experiments/E3.1/E3_1_backtest_scale.py, and the
pair moments of experiments/E10/E10_detection_bound.py (Measured, Tables, var_parts). The E11
experiment code is neither read nor imported.

Checks (one run directory, full or smoke; every size is read from the run's plan):
  1  plan and files: the plan of config.json against E11_config / E9_config (a smoke run lists
     its reduced sizes as a note) and the constants of the protocol; every output present;
     partial/<variant>.json rows equal to the CSV rows; the row set of every CSV;
  2  laws, recomputed from the protocol for the law model of every variant: rho of every rule,
     read treatment and t (E9 law; rho_d sqrt(E[s_K^2]) with the Monte Carlo of the reference
     cells; rho_mean, rho_ref, rho_digital and the per_inference probe and refprobe laws from
     400,000 weight rows with E10's tables; the mixture factors c(t) of the plain, ref, probe
     and refprobe classes per read treatment, and that the run's c(t) solves the mixture
     equation), against fpr.csv, the records and laws.csv (sigma_law, sigma_sim and its
     jackknife standard error, mean, RMS, rel_err, shape_err, tolerance, both flags; E[s_K^2]
     and its standard error for every K, the quadrature, the mixture factors, targets and range
     flags);
  3  statistics rebuilt from the seeds and draw order of the protocol (E9's draws, then the seven
     extra generators), both read treatments: the calibration ensemble at t0 in full for the
     main model (theta of every class, numpy quantile, linear, the calibration histograms, the
     mixture factors; every ensemble in full for a smoke run), the first calibration arrays of
     the other ensembles (their histogram rows at the stored theta, and theta against the merged
     stored histogram), and the first evaluation arrays of every variant at every t
     (exceedances per group, alarmed inferences, sums of u/b and (u/b)^2, stored cells and
     counts above them, detection shares of the four faults, ratio scales; with every array
     rebuilt also the pooled histograms);
  4  from the records of every variant: the bootstrap weights (regenerated), q* and the
     calibration jackknife from the stored histograms, every replicate and jackknife value from
     the stored cells, the point estimates, every BCa and percentile interval and the spread
     columns of fpr.csv, every row of contrasts.csv (with p_bca), detection.csv (applicable,
     detection, group-0 rate, paired excess with its interval, matched-rate columns from the
     pooled histograms, latencies), calibration.csv and primary.csv (both read treatments, Holm
     over the eight tests, the budget columns); the cells exact at every threshold (R2 type);
     the pooled histograms against the cells and the detection shares; the budget criterion,
     the primary claims, the t0 coverage per variant and the law-check summaries against the
     run log, where the log is found;
  5  overhead.csv against the protocol;
  6  R0 type: band_direct and band_ratio against the records of an E9 run with the same
     calibration ensemble, inferences and law, for both read treatments, with the ratio scale
     (results/E9/20261220_0518 for a full run; an E9 smoke run of the same sizes for a smoke run).

Readings of the protocol where it leaves a choice (stated so that a mismatch can be traced):
  - scalar factors b: exceedance |u| > theta b and cells at theta b times the log-spaced edges
    of E9; per-inference or per-group factors: |u / b| > theta and cells at theta times the
    edges; the sums s1, s2 are of u / b; the statistic of the maximum over groups likewise;
  - the law sigma of laws.csv is the class's sigma at t0 times b (probe and refprobe under
    per_time: sigma_d and sigma_ref times sqrt((R - 1) / (4 R)); under per_inference: the
    protocol's formulas at t0); sigma_sim, mean_sim, rms_sim are b times the pooled standard
    deviation, mean and root mean square of u / b; sigma_sim_se is b times the
    leave-one-array-out jackknife standard error of E9; the log's shape summary includes the
    t0 rows (shape error 0);
  - per_inference: the digital rule's draw z_d = a z + sqrt(1 - a^2) z' is that of the
    fault-free array (a from its Vn_data and Vn); a fault changes D_0 and removes the read
    variance of the faulted pair or device but does not redraw z, the probe draw or z_d; the
    digital statistic is unchanged by the two checksum faults;
  - faults are applied to the conductances (an open pair reads 0; a stuck device replaces its
    read; its value g_min or 1, whichever is farther from its target) and D is formed again;
    theta_g, D^, mu, beta and the ratio scales are fault-free;
  - the law-mismatch variant: every law from its law model at the same t/t0, the Monte Carlo
    from its own variant index, G0 and theta from its own calibration ensemble;
  - mixture factor: G0 is the exact empirical survival function P(X > x) of the pooled class
    statistic |u| / theta at t0; bisection on log c, F(mid) > target moves the lower end, the
    upper end is taken. In a small ensemble F is a step function, so tie handling can move the
    end of the bisection by about 1e-8: the run's c(t) is checked to be a root (F - G0(1)
    changes sign within 1e-12 of it) and the own bisection agrees within 1e-6; the counts use
    the run's c(t) where it is a root. Where the calibration ensemble is not rebuilt in full,
    c(t) is recomputed from the stored calibration histograms (log-linear inside a cell)
    within a stated tolerance, and the counts use the run's c(t); range flag: within 1e-9 of
    either end of the bisection range;
  - the Monte Carlo of the reference cells draws arrays of shape (sets, 32) per draw; its
    standard errors are accepted with ddof 0 or 1;
  - p_bca: z0 and the acceleration as in E3.1's bca_interval; the share of replicates below 0
    is taken with the conventions of the share behind z0 (ties count half, clipped to
    [0.5/B, 1 - 0.5/B]); the level solves z0 + (z0 + z)/(1 - a (z0 + z)) = Phi^-1(share);
    p = min(1, max(1/B, 2 min(Phi(z), 1 - Phi(z)))). Where every replicate lies on one side of
    0 the value rests on that clipping (listed in the report);
  - matched rate: the threshold factor is quantile_from_hist of the pooled fault-free histogram
    at 1 - FPR0, rates above it from the pooled histograms, log-linear inside a cell;
    matched_factor_inside: the factor lies strictly inside the range of the edges; the paired
    excess interval is the percentile interval of the stage-2 weighted means of det - group-0
    rate per array; excess_within_n is the mean of the two latencies' difference;
  - primary.csv: lower_than_base_at_5pct = (p_holm < 0.05 and diff < 0); Holm with the step-down
    maximum, capped at 1, over both treatments; within_budget_and_not_below: within budget and
    the smallest BCa lower bound over t at least fpr_lo;
  - overhead: multiply-accumulates per inference R K for mean, ref and digital (X times a
    per-row vector), R for innorm, R + K for probe, R K + R + K for refprobe, 0 otherwise;
    words per time point 2 R K (mu, beta) for ref and refprobe, R K for mean and digital, or the
    weights R C; the leading number of each text column is compared.

Usage (from the repository root):
  python3 -B experiments/E11/independent/e11_check.py --run results/E11/<runstamp>
         [--n-eval-main N] [--n-eval-other N] [--n-cal-main N] [--n-cal-other N] [--all-eval]
         [--cal auto|all|main]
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
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from statistics import NormalDist  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]

from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.measured_model import MeasuredLaw  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import E11Config, READS as CONFIG_READS, RULES as CONFIG_RULES, VARIANTS as CONFIG_VARIANTS  # noqa: E402
from E9_measured_statistics import build, group_defect, residuals_at, streams  # noqa: E402
from E3_1_backtest_scale import (above_from_hist, bca_interval, binom_tail, edges_of,  # noqa: E402
                                 percentile_interval, quantile_from_hist, spreads)
from E10_config import E10Config  # noqa: E402
from E10_detection_bound import Measured, Tables, var_parts  # noqa: E402

# ----------------------------------------------------------------------------------------
# what the protocol fixes
# ----------------------------------------------------------------------------------------
M, CC = 16, 1                          # m, c
LAM = CC / M
KS = (1, 2, 4, 8, 16, 32)              # nested reference-cell sets
REF_LAW_SEED = (20261221, 16, 1, 11)   # weight rows of the laws of the prediction rules
READS = ("per_time", "per_inference")
CLASSES = ("plain", "innorm", "group", "mean", "ref", "probe", "refprobe", "digital")
CLASS_OF_KIND = {"band": "plain", "mixq": "plain", "innorm": "innorm", "group": "group", "mean": "mean",
                 "ref": "ref", "mixq_ref": "ref", "probe": "probe", "mixq_probe": "probe",
                 "refprobe": "refprobe", "mixq_refprobe": "refprobe", "digital": "digital"}
STAT_OF_CLASS = {"plain": "base", "innorm": "base", "group": "base", "mean": "mean", "ref": "ref",
                 "probe": "probe", "refprobe": "refprobe", "digital": "digital"}
MIX_CLASSES = ("plain", "ref", "probe", "refprobe")
LAW_KINDS = ("band", "mean", "ref", "probe", "refprobe", "digital")
FAULTS = ("checksum_column_open", "data_column_open", "checksum_device_stuck", "data_device_stuck")
CHECKSUM_FAULTS = ("checksum_column_open", "checksum_device_stuck")      # not seen by the digital checksum
METRICS = ("fpr", "alarm")
OUTPUTS = ("config.json", "fpr.csv", "contrasts.csv", "detection.csv", "laws.csv",
           "calibration.csv", "primary.csv", "overhead.csv")
PROTOCOL_E11 = dict(m=16, c=1, fpr0=0.01, seed_base=20261225, branch_extra_cal=71, branch_extra_eval=81,
                    k_max=32, branch_bootstrap=91, law_seed_ref=20261226, mix_c_lo=0.05, mix_c_hi=1000.0,
                    mix_steps=60, law_tol_probe=0.02, faults=list(FAULTS), latency_n=[10, 100, 1000],
                    contrast_bases=["band_ratio", "band_direct"],
                    primary_rules=["mixq_ratio", "band_ratio_K8", "probe_direct", "refprobe_direct"],
                    primary_variant="hermes1_fresh", fpr_lo=0.005)
PROTOCOL_E11_FULL = dict(n_cal=500, n_group_cal=2000, n_ref_mc=200_000, law_rows=400_000)
PROTOCOL_E9 = dict(R=128, C=128, w_sigma=0.5, g_ref=0.5, horizon_s=2.0e8, seed_base=20261220,
                   branch_cal=31, branch_eval=41, law_seed=20261221, hist_lo=0.25, hist_hi=4.0,
                   hist_bins=2048, window_lo=0.9, window_hi=1.1, ci_level=0.95, fpr_budget_ucb=0.015,
                   law_tol_rel=0.05)
PROTOCOL_E9_FULL = dict(n_mvm=2000, n_boot=2000, law_rows=400_000)
# (variant, data model, g_min, n_eval, evaluation branch, law model) of the protocol's "Variants"
PROTOCOL_VARIANTS = [["hermes1", "hermes1", 0.05, 1000, 41, "hermes1"],
                     ["hermes1_fresh", "hermes1", 0.05, 1000, 42, "hermes1"],
                     ["hermes2", "hermes2", 0.05, 500, 41, "hermes2"],
                     ["pcmlike", "pcmlike", 0.05, 500, 41, "pcmlike"],
                     ["hermes1_gmin0", "hermes1", 0.0, 500, 41, "hermes1"],
                     ["hermes2_data_hermes1_laws", "hermes2", 0.05, 500, 41, "hermes1"]]
E9_FORMAL = REPO / "results" / "E9" / "20261220_0518"
MAIN_VARIANTS = ("hermes1", "hermes1_fresh")

TOL_LAW = 1e-9        # laws recomputed exactly (relative)
TOL_REC = 1e-12       # values recomputed from the records (relative)
TOL_SUM = 1e-10       # sums of u/b and (u/b)^2 (relative to the largest |value| of the block)
TOL_SCALE = 1e-12     # ratio scales (relative)
TOL_MIX = 1e-6        # c(t) of the own bisection with the exact empirical G0 against the run (relative)
TOL_ROOT = 1e-12      # the run's c(t) is a root of the mixture equation within this relative distance
TOL_MIX_HIST = 5e-4   # c(t) from the stored calibration histograms (relative), see the docstring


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

    def _shape_ok(self, it, a, b, where):
        if np.shape(a) != np.shape(b):
            it["bad"] += 1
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

    def scaled(self, name, mine, ref, tol, where=""):
        """max |mine - ref| / max |ref| over the block."""
        it = self._item(name, "scaled", tol)
        if not self._shape_ok(it, mine, ref, where):
            return
        mine = np.atleast_1d(np.asarray(mine, dtype=float))
        ref = np.atleast_1d(np.asarray(ref, dtype=float))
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


class Plan:
    """The parameters of a plan dict as attributes (the dataclass of the current plan may differ)."""

    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, tuple(v) if isinstance(v, list) else v)


def t_grid(dev, e9):
    k = 0
    while dev.t0_s * 10.0 ** k < e9.horizon_s * (1.0 - 1e-12):
        k += 1
    return [10.0 ** i for i in range(k + 1)]


def window_of(q_all, log_e, e9):
    """Stored-cell window of E9: at least [window_lo, window_hi], widened to every factor used."""
    lo = min(e9.window_lo, float(np.min(q_all)))
    hi = max(e9.window_hi, float(np.max(q_all)))
    j_lo = max(int(np.searchsorted(log_e, np.log(lo), side="left")) - 1, 1)
    j_hi = min(int(np.searchsorted(log_e, np.log(hi), side="left")), len(log_e) - 2)
    return j_lo, j_hi


def cells_of(stat, thr, j_lo, j_hi, n_full):
    """Window cells j_lo ... j_hi + 1 (cell i: i thresholds strictly below), the count above them,
    and the full histogram of n_full cells."""
    idx = np.searchsorted(thr, np.ravel(stat), side="left")
    full = np.bincount(idx, minlength=n_full)
    return full[j_lo:j_hi + 2].astype(np.int64), int(full[j_hi + 2:].sum()), full


def counts_at_q(cells, above, log_e, j_lo, qs):
    """Per array and t, exceedances of q times the threshold from the stored cells (log-linear
    split): (B, n, T); and whether every q lies inside the stored cells."""
    cells = cells.astype(np.int64)
    ctw = np.concatenate([np.cumsum(cells[..., ::-1], axis=-1)[..., ::-1],
                          np.zeros(cells.shape[:-1] + (1,), np.int64)], axis=-1) + above.astype(np.int64)[..., None]
    lq = np.log(np.asarray(qs, dtype=float))
    j = np.searchsorted(log_e, lq, side="left") - 1          # e[j] < q <= e[j+1]
    k = j + 1 - j_lo
    inside = (k >= 0) & (k <= cells.shape[-1] - 1)
    kk = np.clip(k, 0, cells.shape[-1] - 1)
    part = (log_e[j + 1] - lq) / (log_e[j + 1] - log_e[j])
    out = ctw[:, :, kk + 1].transpose(2, 0, 1) + part[:, None, None] * cells[:, :, kk].transpose(2, 0, 1)
    return out, bool(np.all(inside))


def ctop_of(h):
    return np.concatenate([np.cumsum(h[::-1])[::-1], [0]])


def bisect_c(g0, target, s, rho, e11):
    """Mixture factor: bisection in log c, F(mid) > target moves the lower end; the upper end."""
    a, b = math.log(e11.mix_c_lo), math.log(e11.mix_c_hi)
    for _ in range(int(e11.mix_steps)):
        mid = 0.5 * (a + b)
        if float(np.mean(g0(math.exp(mid) / (s * rho)))) > target:
            a = mid
        else:
            b = mid
    return math.exp(b)


def mixture_exact(xs_sorted, s_mc, rho_dir, e11):
    """c(t) and G0(1) from the exact empirical survival function of the sorted pooled values."""
    n = xs_sorted.size

    def g0(x):
        return (n - np.searchsorted(xs_sorted, x, side="right")) / n

    target = float(g0(np.array([1.0]))[0])
    c = np.ones(len(rho_dir))
    for ti in range(1, len(rho_dir)):
        c[ti] = bisect_c(g0, target, s_mc[ti], rho_dir[ti], e11)
    return c, target, g0


def is_root(g0, target, s, rho, c):
    """F(c) - G0(1) changes sign within TOL_ROOT of c (F decreasing; ties of the empirical G0 allowed)."""
    slack = 64.0 * np.finfo(float).eps * target
    lo = float(np.mean(g0(c * (1.0 - TOL_ROOT) / (s * rho))))
    hi = float(np.mean(g0(c * (1.0 + TOL_ROOT) / (s * rho))))
    return lo >= target - slack and hi <= target + slack


def mixture_hist(h, log_e, s_mc, rho_dir, e11):
    """c(t) from a merged calibration histogram at theta times the edges (log-linear in a cell)."""
    n = float(h.sum())
    ct = ctop_of(h)

    def g0(x):
        lx = np.log(x)
        j = np.searchsorted(log_e, lx, side="left") - 1
        jc = np.clip(j, 0, len(log_e) - 2)
        frac = (log_e[jc + 1] - lx) / (log_e[jc + 1] - log_e[jc])
        val = ct[jc + 2] + frac * h[jc + 1]
        val = np.where(j < 0, ct[0], np.where(j >= len(log_e) - 1, ct[-1], val))
        return val / n

    target = float(g0(np.array([1.0]))[0])
    c = np.ones(len(rho_dir))
    for ti in range(1, len(rho_dir)):
        c[ti] = bisect_c(g0, target, s_mc[ti], rho_dir[ti], e11)
    return c, target


_ND = NormalDist()


def bca_p(boot, est, jackknives):
    """Two-sided p value from inverting the BCa interval at 0: z0 and the acceleration as in E3.1's
    bca_interval; the share of replicates below 0 with E3.1's conventions for the share behind z0
    (ties count half, clipped to [0.5/B, 1 - 0.5/B]); twice the one-sided level, at least 1/B."""
    B = len(boot)
    frac = (np.sum(boot < est) + 0.5 * np.sum(boot == est)) / B
    frac = min(max(frac, 0.5 / B), 1.0 - 0.5 / B)
    z0 = _ND.inv_cdf(frac)
    num, den = 0.0, 0.0
    for jk in jackknives:
        n = len(jk)
        u = (n - 1) * (jk.mean() - jk)
        num += float((u ** 3).sum()) / n ** 3
        den += float((u ** 2).sum()) / n ** 2
    acc = num / (6.0 * den ** 1.5) if den > 0 else 0.0
    q = (np.sum(boot < 0) + 0.5 * np.sum(boot == 0)) / B
    q = min(max(q, 0.5 / B), 1.0 - 0.5 / B)
    w = _ND.inv_cdf(q) - z0
    if 1.0 + acc * w <= 0.0:
        return 1.0 / B
    lev = _ND.cdf(w / (1.0 + acc * w) - z0)
    return min(1.0, max(1.0 / B, 2.0 * min(lev, 1.0 - lev)))


def one_sided(boot):
    """Every replicate on one side of 0 (where the clipping of the share decides p_bca)."""
    return bool(np.all(boot < 0) or np.all(boot > 0))


# ----------------------------------------------------------------------------------------
# laws (protocol "Rules", "Laws", "Monte Carlo of the reference cells")
# ----------------------------------------------------------------------------------------
class LawModel:
    """The laws of one law model (device, g_min) on a grid of t/t0."""

    def __init__(self, dev, g_min, e9, e11, tg):
        self.tg = tg
        T = len(tg)
        R = e9.R
        law = MeasuredLaw(dev, g_min, e9.w_sigma, e9.R, e9.g_ref, e9.law_rows, e9.law_seed, read_noise=True)
        self.sig_d = law.sigma_r(M, CC, tg, False)
        self.sig_r = law.sigma_r(M, CC, tg, True)
        self.rho_d = self.sig_d / self.sig_d[0]
        self.rho_r = self.sig_r / self.sig_r[0]
        self.es2q = np.array([law.es2(t) for t in tg])
        e10 = E10Config()
        self.tab = Tables(Measured(dev, g_min, e10, read=True), e10)
        tab0 = Tables(Measured(dev, g_min, e10, read=False), e10)
        v = self.tab.v
        wr = np.random.default_rng(np.random.SeedSequence(list(REF_LAW_SEED)))
        w = np.clip(wr.normal(0.0, e9.w_sigma, (e11.law_rows, M)), -1.0, 1.0)
        U = np.clip(LAM * w.sum(axis=1), -1.0, 1.0)
        _, ve_t0 = self.tab.at(tg[0])
        var_t0 = var_parts(ve_t0, v, w, U, LAM, 1, False)
        s2 = {k: np.empty(T) for k in ("mean", "ref", "digital", "probe_pi", "refprobe_pi")}
        for ti, t in enumerate(tg):
            h, ve = self.tab.at(t)
            _, ve_nr = tab0.at(t)
            var = var_parts(ve, v, w, U, LAM, 1, False)
            var0 = var_parts(ve_nr, v, w, U, LAM, 1, False)
            cov = var_parts(self.tab.cov(t, tg[0], 0.0), v, w, U, LAM, 1, False)
            vdig = var_parts(ve, v, w, U, LAM, 1, True)
            mu = np.interp(U, v, h) - LAM * np.interp(w, v, h).sum(axis=-1)
            vn = var - var0
            rem = var - cov ** 2 / var_t0
            read_part = (R / 3.0) * float(np.mean(vn)) + (0.25 + 1.0 / (12.0 * R)) * R * float(np.mean(vn))
            s2["mean"][ti] = (R / 3.0) * float(np.mean(var))
            s2["ref"][ti] = (R / 3.0) * float(np.mean(rem))
            s2["digital"][ti] = (R / 3.0) * float(np.mean(vdig))
            s2["probe_pi"][ti] = (R - 1) / 12.0 * float(np.mean(var0 + mu ** 2)) + read_part
            s2["refprobe_pi"][ti] = (R - 1) / 12.0 * float(np.mean(rem - vn)) + read_part
        del w, U
        self.sig = {k: np.sqrt(v_) for k, v_ in s2.items()}
        self.rho = {k: v_ / v_[0] for k, v_ in self.sig.items()}
        self.f_probe = math.sqrt((R - 1) / (4.0 * R))

    def rho_class(self, cls, rd):
        """The direct time factor of a class under a read treatment."""
        if cls in ("plain", "innorm", "group"):
            return self.rho_d
        if cls == "probe":
            return self.rho_d if rd == "per_time" else self.rho["probe_pi"]
        if cls == "refprobe":
            return self.rho["ref"] if rd == "per_time" else self.rho["refprobe_pi"]
        return self.rho[cls]                                  # mean, ref, digital

    def sigma0_class(self, cls, rd):
        if cls == "plain":
            return float(self.sig_d[0])
        if cls == "probe":
            return float(self.sig_d[0]) * self.f_probe if rd == "per_time" else float(self.sig["probe_pi"][0])
        if cls == "refprobe":
            return float(self.sig["ref"][0]) * self.f_probe if rd == "per_time" else float(self.sig["refprobe_pi"][0])
        return float(self.sig[cls][0])


class RefMC:
    """Monte Carlo of 32 reference cells per set (law model device, variant index)."""

    def __init__(self, dev, vi, e9, e11, tg):
        n, kmax = int(e11.n_ref_mc), int(e11.k_max)
        T = len(tg)
        rng = np.random.default_rng(np.random.SeedSequence([e11.law_seed_ref, vi]))
        g = np.full((n, kmax), e9.g_ref)
        xi = rng.standard_normal((n, kmax))
        ze = rng.standard_normal((n, kmax))
        e0 = rng.standard_normal((n, kmax))
        gp = dev.program(g, xi)
        nu = dev.drift_nu(g, ze)
        G0 = dev.read(gp, dev.drifted(gp, nu, tg[0]), tg[0], e0)
        idx = np.array(KS) - 1
        c0 = np.cumsum(G0, axis=1)[:, idx]
        self.es2 = np.ones((T, len(KS)))
        self.se = {0: np.zeros((T, len(KS))), 1: np.zeros((T, len(KS)))}
        self.s1 = {0: np.ones(n)}
        for ti in range(1, T):
            t = tg[ti]
            e = rng.standard_normal((n, kmax))
            sk = c0 / np.cumsum(dev.read(gp, dev.drifted(gp, nu, t), t, e), axis=1)[:, idx]
            s2 = sk * sk
            self.es2[ti] = s2.mean(axis=0)
            for dd in (0, 1):
                self.se[dd][ti] = np.std(s2, axis=0, ddof=dd) / math.sqrt(n)
            self.s1[ti] = sk[:, 0].copy()


def base_factors(rules, law, mc, mix, rd):
    """b(t) of every rule under a read treatment, without the per-inference and per-group parts."""
    sq = np.sqrt(law.es2q)
    out = {}
    for name, ro, kc, kind in rules:
        ratio = ro == "ratio"
        cls = CLASS_OF_KIND[kind]
        if kind.startswith("mixq"):
            out[name] = mix[cls]
        elif kind == "band" and ratio and kc > 1:
            out[name] = law.sig_d * np.sqrt(mc.es2[:, KS.index(kc)]) / law.sig_d[0]
        elif kind in ("band", "innorm", "group"):
            out[name] = law.rho_r if ratio else law.rho_d
        else:
            out[name] = law.rho_class(cls, rd) * (sq if ratio else 1.0)
    return out


# ----------------------------------------------------------------------------------------
# arrays (protocol "Arrays, inputs, read noise", "Variants", "Extra draws per array")
# ----------------------------------------------------------------------------------------
class Array:
    """One array of E9 with the six extra generators of E11; read states in time order."""

    def __init__(self, e9, e11, dev, g_min, branch_e9, branch_extra, a, N, law):
        self.e9, self.dev, self.law, self.g_min = e9, dev, law, g_min
        R, C = e9.R, e9.C
        self.R, self.C, self.K = R, C, C // M
        rd_, self.rr, self.ri, rin = streams(e9, branch_e9, M, CC, a)
        self.arr = build(e9, dev, g_min, M, CC, rd_, rin, N)
        W = np.clip(streams(e9, branch_e9, M, CC, a)[0].normal(0.0, e9.w_sigma, (R, C)), -1.0, 1.0)
        self.w3 = W.reshape(R, self.K, M)
        self.U = np.clip(LAM * self.w3.sum(axis=2), -1.0, 1.0)
        X = self.arr["X"]
        self.X = X
        self.XX = X * X
        self.xbar = X.mean(axis=1)
        self.xn = np.sqrt((X * X).sum(axis=1)) / math.sqrt(R / 3.0)
        g = [np.random.default_rng(s) for s in
             np.random.SeedSequence([e11.seed_base, branch_extra, M, CC, a]).spawn(7)]
        nx = int(e11.k_max) - 1
        xi = g[0].standard_normal(nx)
        ze = g[0].standard_normal(nx)
        self.gpx = dev.program(np.full(nx, e9.g_ref), xi)
        self.nux = dev.drift_nu(np.full(nx, e9.g_ref), ze)
        t0 = 1.0
        a_ = self.arr
        ep = g[1].standard_normal(a_["gp"].shape)
        en = g[1].standard_normal(a_["gn"].shape)
        Lh = dev.read(a_["gp"], dev.drifted(a_["gp"], a_["nup"], t0), t0, ep) - \
            dev.read(a_["gn"], dev.drifted(a_["gn"], a_["nun"], t0), t0, en)
        self.Dhat = group_defect(Lh, M, CC, C)
        self.Xg = g[2].random((int(e11.n_group_cal), R))
        self.g_reads, self.g_probe, self.g_group, self.g_dig = g[3], g[4], g[5], g[6]
        self.cell0 = None
        self.theta_g = None
        self._c = {}

    def read_state(self, t):
        """E9's draws at t (read generator: eta+, eta-, then the reference device; inference
        generator: N x K normals), the extra reference cells and the probe normals."""
        dev, a = self.dev, self.arr
        K = self.K
        Gp = dev.drifted(a["gp"], a["nup"], t)
        Gn = dev.drifted(a["gn"], a["nun"], t)
        ep, en = self.rr.standard_normal((2,) + Gp.shape)
        Gp_r = dev.read(a["gp"], Gp, t, ep)
        Gn_r = dev.read(a["gn"], Gn, t, en)
        F = float(dev.read_factor(t))
        vp = (np.abs(Gp) * dev.q_read(a["gp"]) * F) ** 2
        vn = (np.abs(Gn) * dev.q_read(a["gn"]) * F) ** 2
        z = self.ri.standard_normal((self.X.shape[0], K))
        Grd = dev.drifted(np.array(a["gr"]), np.array(a["nur"]), t)
        er = self.rr.standard_normal()
        Gr = float(dev.read(np.array(a["gr"]), Grd, t, er))
        eta = self.g_reads.standard_normal(self.gpx.size)
        Gx = dev.read(self.gpx, dev.drifted(self.gpx, self.nux, t), t, eta)
        zp = self.g_probe.standard_normal(K)
        zd = self.g_dig.standard_normal((self.X.shape[0], K))
        cells = np.concatenate([[Gr], Gx])
        if self.cell0 is None:
            self.cell0 = cells.copy()
        idx = np.array(KS) - 1
        s = np.cumsum(self.cell0)[idx] / np.cumsum(cells)[idx]
        return dict(t=t, Gp=Gp, Gn=Gn, Gp_r=Gp_r, Gn_r=Gn_r, vp=vp, vn=vn, z=z, zp=zp, zd=zd, s=s, Gr=Gr)

    def pieces(self, st, rd, L, vp=None, vn=None):
        """Residual r, probe residual P and the digital residual of a treatment for the pair values L
        (per_time: the reads; per_inference: the drifted conductances and the read variances)."""
        R, C, K = self.R, self.C, self.K
        X = self.X
        D = group_defect(L, M, CC, C)
        Ddig = self.ck_dig(st["t"]) - LAM * L[:, :C].reshape(R, K, M).sum(axis=2)
        if rd == "per_time":
            return X @ D, D.sum(axis=0), X @ Ddig
        vc = vp + vn
        Vn = vc[:, C:] + LAM ** 2 * vc[:, :C].reshape(-1, K, M).sum(axis=2)
        Vd = LAM ** 2 * vc[:, :C].reshape(-1, K, M).sum(axis=2)
        z = st["z"]
        vx = self.XX @ Vn
        vdx = self.XX @ Vd
        r = X @ D + np.sqrt(vx) * z
        P = D.sum(axis=0) + np.sqrt(Vn.sum(axis=0)) * st["zp"]
        if "zdig" not in st:
            # the read draw of the digital rule, z_d = a z + sqrt(1 - a^2) z', a from the fault-free array
            a = np.sqrt(vdx / vx)
            st["zdig"] = a * z + np.sqrt(1.0 - a * a) * st["zd"]
        rdig = X @ Ddig + np.sqrt(vdx) * st["zdig"]
        return r, P, rdig

    def fault_free(self, st, rd):
        if rd == "per_time":
            return self.pieces(st, rd, st["Gp_r"] - st["Gn_r"])
        return self.pieces(st, rd, st["Gp"] - st["Gn"], st["vp"], st["vn"])

    def faulted(self, st, rd, fault):
        C = self.C
        if rd == "per_inference" and "zdig" not in st:
            self.fault_free(st, rd)
        if rd == "per_time":
            gp, gn = st["Gp_r"], st["Gn_r"]
        else:
            gp, gn = st["Gp"], st["Gn"]
        L = gp - gn
        vp, vn = st["vp"].copy(), st["vn"].copy()
        if fault == "checksum_column_open":
            L[:, C] = 0.0
            vp[:, C] = vn[:, C] = 0.0
        elif fault == "data_column_open":
            L[:, 0] = 0.0
            vp[:, 0] = vn[:, 0] = 0.0
        elif fault == "checksum_device_stuck":
            L[0, C] = self.stuck_value(self.U[0, 0]) - gn[0, C]
            vp[0, C] = 0.0
        elif fault == "data_device_stuck":
            L[0, 0] = self.stuck_value(self.w3[0, 0, 0]) - gn[0, 0]
            vp[0, 0] = 0.0
        else:
            raise ValueError(fault)
        r, P, rdig = self.pieces(st, rd, L, vp, vn)
        if fault in CHECKSUM_FAULTS:
            rdig = self.fault_free(st, rd)[2]      # the digital checksum does not see the analog checksum
        return r, P, rdig

    def stuck_value(self, v):
        """g_min or g_max (1), whichever is farther from the target of the positive device storing v."""
        target = self.g_min + (1.0 - self.g_min) * max(float(v), 0.0)
        return self.g_min if target - self.g_min > 1.0 - target else 1.0

    def set_theta_g(self, st0, fpr0):
        """theta_g per treatment from the separate t0 read of generator 6 (fault-free)."""
        a, dev, C = self.arr, self.dev, self.C
        t0 = st0["t"]
        e6p = self.g_group.standard_normal(a["gp"].shape)
        e6n = self.g_group.standard_normal(a["gn"].shape)
        Lg = dev.read(a["gp"], st0["Gp"], t0, e6p) - dev.read(a["gn"], st0["Gn"], t0, e6n)
        z6 = self.g_group.standard_normal((self.Xg.shape[0], self.K))
        vc = st0["vp"] + st0["vn"]
        Vn = vc[:, C:] + LAM ** 2 * vc[:, :C].reshape(-1, self.K, M).sum(axis=2)
        D0 = group_defect(st0["Gp"] - st0["Gn"], M, CC, C)
        rg = {"per_time": self.Xg @ group_defect(Lg, M, CC, C),
              "per_inference": self.Xg @ D0 + np.sqrt((self.Xg * self.Xg) @ Vn) * z6}
        self.theta_g = {rd: np.quantile(np.abs(rg[rd]), 1.0 - fpr0, axis=0) for rd in READS}

    def _hw(self, t):
        if ("hw", t) not in self._c:
            tab = self.law.tab
            h, _ = tab.at(t)
            self._c[("hw", t)] = (np.interp(self.U, tab.v, h), np.interp(self.w3, tab.v, h).sum(axis=-1))
        return self._c[("hw", t)]

    def ck_dig(self, t):
        return LAM * self._hw(t)[1]

    def mu(self, t):
        hu, hw = self._hw(t)
        return hu - LAM * hw

    def pred(self, t):
        """pred_i(t) = mu_i(t) + beta_i(t) (D^_i - mu_i(t0)), E10 pair moments (R x K)."""
        tab = self.law.tab
        t0 = self.law.tg[0]
        if "var0" not in self._c:
            _, ve0 = tab.at(t0)
            self._c["var0"] = var_parts(ve0, tab.v, self.w3, self.U, LAM, 1, False)
        beta = var_parts(tab.cov(t, t0, 0.0), tab.v, self.w3, self.U, LAM, 1, False) / self._c["var0"]
        return self.mu(t) + beta * (self.Dhat - self.mu(t0))


def class_stats(arr, r, P, rdig, XP, Xmu, Pone):
    """The direct statistics of the classes (N x K): base, mean, ref, probe, refprobe, digital."""
    xb = arr.xbar[:, None]
    return {"base": r, "mean": r - Xmu, "ref": r - XP, "probe": r - xb * P[None, :],
            "refprobe": (r - XP) - xb * (P - Pone)[None, :], "digital": rdig}


def rule_values(rules, stats, s, ti, bases, arr, rd, col=None):
    """Per rule (u, b_scalar, b_full): u of the rule, the scalar factor at t and, for a factor per
    inference or per group, the full factor (else None)."""
    out = {}
    for name, ro, kc, kind in rules:
        cls = CLASS_OF_KIND[kind]
        u = stats[STAT_OF_CLASS[cls]]
        if col is not None:
            u = u[:, col:col + 1]
        if ro == "ratio":
            u = s[KS.index(kc)] * u
        b = float(bases[name][ti])
        if kind == "innorm":
            bf = b * arr.xn[:, None]
        elif kind == "group":
            tg_ = arr.theta_g[rd] if col is None else arr.theta_g[rd][col:col + 1]
            bf = b * tg_[None, :]
        else:
            bf = None
        out[name] = (u, b, bf)
    return out


# ----------------------------------------------------------------------------------------
# part 1: plan and files
# ----------------------------------------------------------------------------------------
def check_plan(chk, cj, plan, smoke):
    e11p, e9p = plan.get("e11", {}), plan.get("e9", {})
    chk.flag("plan: config of config.json equal to the plan's E11 parameters", cj.get("config") == e11p)
    for k, v in PROTOCOL_E11.items():
        chk.flag("plan: E11 constants of the protocol (seeds, branches, K, FPR0, faults, mixture, primary)",
                 jnorm(e11p.get(k)) == jnorm(v), f"{k}: {e11p.get(k)} vs {v}")
    for k, v in PROTOCOL_E9.items():
        chk.flag("plan: E9 constants of the protocol (array, seeds, cells, intervals, budget)",
                 jnorm(e9p.get(k)) == jnorm(v), f"{k}: {e9p.get(k)} vs {v}")
    chk.flag("plan: rules equal E11_config.RULES", jnorm(plan.get("rules")) == jnorm(CONFIG_RULES))
    chk.flag("plan: read treatments equal E11_config.READS and the protocol",
             jnorm(plan.get("reads")) == jnorm(CONFIG_READS) == list(READS))
    pv = plan.get("variants", [])
    keep = (0, 1, 2, 4, 5)
    chk.flag("plan: variants (name, data model, g_min, branch, law model) of E11_config and the protocol",
             [[v[i] for i in keep] for v in pv] == [[v[i] for i in keep] for v in jnorm(CONFIG_VARIANTS)]
             == [[v[i] for i in keep] for v in PROTOCOL_VARIANTS])
    chk.flag("plan: 24 rules, every kind known", len(plan.get("rules", [])) == 24 and
             all(r[3] in CLASS_OF_KIND for r in plan.get("rules", [])))
    if not smoke:
        chk.flag("plan: E11 parameters equal E11_config (full run)", e11p == jnorm(dataclasses.asdict(E11Config())))
        chk.flag("plan: E9 parameters equal E9_config (full run)", e9p == jnorm(dataclasses.asdict(E9Config())))
        chk.flag("plan: variants equal E11_config.VARIANTS and the protocol (full run)",
                 jnorm(pv) == jnorm(CONFIG_VARIANTS) == PROTOCOL_VARIANTS)
        for k, v in PROTOCOL_E11_FULL.items():
            chk.flag("plan: full sizes of the protocol", e11p.get(k) == v, f"{k}: {e11p.get(k)} vs {v}")
        for k, v in PROTOCOL_E9_FULL.items():
            chk.flag("plan: full sizes of the protocol", e9p.get(k) == v, f"{k}: {e9p.get(k)} vs {v}")
    else:
        full11 = jnorm(dataclasses.asdict(E11Config()))
        full9 = jnorm(dataclasses.asdict(E9Config()))
        d11 = [f"{k} {e11p.get(k)} (plan {full11[k]})" for k in full11 if e11p.get(k) != full11[k]]
        d9 = [f"{k} {e9p.get(k)} (plan {full9[k]})" for k in full9 if e9p.get(k) != full9[k]]
        dv = [f"n_eval {v[0]} {v[3]} (plan {w[3]})" for v, w in zip(pv, CONFIG_VARIANTS) if v[3] != w[3]]
        chk.note("(note) smoke run, reduced sizes", "; ".join(d11 + d9 + dv) or "none")
        chk.flag("plan: smoke changes only sizes", all(
            k in ("n_cal", "n_group_cal", "n_ref_mc", "law_rows") for k in full11 if e11p.get(k) != full11[k]) and all(
            k in ("n_mvm", "n_boot", "law_rows", "n_cal", "n_eval", "n_eval_main") for k in full9
            if e9p.get(k) != full9[k]) and set(full11) == set(e11p))


class Tabs:
    """The CSV outputs of the run (rows as dicts of strings)."""

    def __init__(self, run):
        self.missing = [n for n in OUTPUTS if not (run / n).exists()]
        self.raw = {}
        for n in ("fpr", "contrasts", "detection", "laws", "calibration", "overhead", "primary"):
            p = run / f"{n}.csv"
            self.raw[n] = read_csv(p) if p.exists() else []


def check_partials(chk, run, tabs, variants):
    keymap = {"fpr": "fpr", "contrasts": "contrasts", "detection": "detection", "laws": "laws", "cal": "calibration"}
    agg = {k: [] for k in keymap}
    for v in variants:
        p = run / "partial" / f"{v[0]}.json"
        chk.flag("files: partial/<variant>.json and records/<variant>.npz present",
                 p.exists() and (run / "records" / f"{v[0]}.npz").exists(), v[0])
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for k in keymap:
            agg[k] += d.get(k, [])
        ok = d.get("ok", {})
        chk.flag("files: the run's own R2 flags in partial/<variant>.json true",
                 bool(ok) and all(bool(x) for x in ok.values()), f"{v[0]}: {ok}")

    def same(a, b):
        if a == b:
            return True
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            return False

    for k, csvname in keymap.items():
        rows = tabs.raw[csvname]
        part = agg[k]
        ok = len(rows) == len(part)
        bad = ""
        if ok:
            # a CSV holds the union of the columns of its rows; a column a row lacks is empty
            for i, (r, q) in enumerate(zip(rows, part)):
                if not set(q.keys()) <= set(r.keys()):
                    ok, bad = False, f"row {i} columns {sorted(set(q.keys()) - set(r.keys()))}"
                    break
                for c_ in r:
                    pv = q.get(c_, "")
                    pv = "" if pv is None else (str(pv) if not isinstance(pv, str) else pv)
                    if not same(r[c_], pv):
                        ok, bad = False, f"row {i} column {c_}: {r[c_]} vs {pv}"
                        break
                if not ok:
                    break
        else:
            bad = f"{len(rows)} CSV rows vs {len(part)} partial rows"
        chk.flag(f"files: partial rows equal {csvname}.csv rows", ok, bad)


def check_rowsets(chk, tabs, variants, tgs, e11, rules):
    names = [r[0] for r in rules]
    law_rules = [r[0] for r in rules if r[3] in LAW_KINDS]
    exp = {k: [] for k in ("fpr", "contrasts", "detection", "laws", "calibration", "overhead", "primary")}
    for v in variants:
        tg = tgs[v[0]]
        for rd in READS:
            for rn in names:
                for t in tg:
                    exp["fpr"].append((v[0], rd, rn, tkey(t)))
                    for f in e11.faults:
                        exp["detection"].append((v[0], rd, rn, f, tkey(t)))
            for base in e11.contrast_bases:
                for rn in names:
                    if rn != base:
                        for met in METRICS:
                            for t in tg:
                                exp["contrasts"].append((v[0], rd, rn, base, met, tkey(t)))
            for t in tg:
                for rn in law_rules:
                    exp["laws"].append((v[0], rd, rn, tkey(t)))
            for cl in CLASSES:
                exp["calibration"].append((v[0], rd, cl))
        for t in tg:
            exp["laws"].append((v[0], "", "<reference cells>", tkey(t)))
    exp["overhead"] = [(rn,) for rn in names]
    pv = [v for v in variants if v[0] == e11.primary_variant]
    if pv:
        tl = tkey(tgs[pv[0][0]][-1])
        exp["primary"] = [(e11.primary_variant, rd, rn, "band_ratio", tl) for rd in READS for rn in e11.primary_rules]
    got = {
        "fpr": [(r["variant"], r["read"], r["rule"], tkey(r["t_rel"])) for r in tabs.raw["fpr"]],
        "contrasts": [(r["variant"], r["read"], r["rule"], r["base"], r["metric"], tkey(r["t_rel"]))
                      for r in tabs.raw["contrasts"]],
        "detection": [(r["variant"], r["read"], r["rule"], r["fault"], tkey(r["t_rel"])) for r in tabs.raw["detection"]],
        "laws": [(r["variant"], r.get("read", ""), "<reference cells>" if r.get("es2_quadrature", "") != "" else r["rule"],
                  tkey(r["t_rel"])) for r in tabs.raw["laws"]],
        "calibration": [(r["variant"], r["read"], r["class"]) for r in tabs.raw["calibration"]],
        "overhead": [(r["rule"],) for r in tabs.raw["overhead"]],
        "primary": [(r["variant"], r["read"], r["rule"], r["base"], tkey(r["t_rel"])) for r in tabs.raw["primary"]],
    }
    for k in exp:
        ok = sorted(exp[k]) == sorted(got[k]) and len(set(got[k])) == len(got[k])
        miss = sorted(set(exp[k]) - set(got[k]))[:2]
        extra = sorted(set(got[k]) - set(exp[k]))[:2]
        chk.flag(f"csv: row set of {k}.csv", ok,
                 f"{len(got[k])} rows, {len(exp[k])} expected; missing {miss}; unexpected {extra}")


# ----------------------------------------------------------------------------------------
# part 5: overhead
# ----------------------------------------------------------------------------------------
def ints_in(s):
    return [int(x) for x in re.findall(r"\d+", s or "")]


def check_overhead(chk, tabs, e9, e11, rules):
    R, C, K = e9.R, e9.C, e9.C // M
    for name, ro, kc, kind in rules:
        rows = [r for r in tabs.raw["overhead"] if r["rule"] == name]
        if len(rows) != 1:
            continue
        r = rows[0]
        cls = CLASS_OF_KIND[kind]
        uses_ref = cls in ("ref", "refprobe")
        uses_probe = cls in ("probe", "refprobe")
        st0 = ints_in(r.get("words_stored_at_t0"))
        chk.flag("overhead.csv: columns from the protocol",
                 st0[:1] == [R * K if uses_ref else (K if cls == "group" else 0)],
                 f"{name} words_stored_at_t0: {r.get('words_stored_at_t0')}")
        exp = {
            "readout": ro,
            "reference_cells_per_array": kc,
            "macs_per_inference": {"innorm": R, "mean": R * K, "ref": R * K, "probe": R + K,
                                   "refprobe": R * K + R + K, "digital": R * K}.get(cls, 0),
            "t0_measurement_inferences": R if uses_ref else (int(e11.n_group_cal) if cls == "group" else 0),
            "probe_inferences_per_time_point": 1 if uses_probe else 0,
        }
        for k, v in exp.items():
            got = r.get(k)
            ok = (got == v) if isinstance(v, str) else (got not in (None, "") and float(got) == float(v))
            chk.flag("overhead.csv: columns from the protocol", ok, f"{name} {k}: {got} vs {v}")
        wp = ints_in(r.get("words_per_time_point_or_weights"))
        exp_wp = [2 * R * K, R * C] if uses_ref else ([R * K, R * C] if cls in ("mean", "digital") else [0])
        chk.flag("overhead.csv: columns from the protocol", wp == exp_wp,
                 f"{name} words_per_time_point_or_weights: {r.get('words_per_time_point_or_weights')} vs {exp_wp}")


# ----------------------------------------------------------------------------------------
# part 3a: calibration ensembles at t0
# ----------------------------------------------------------------------------------------
_FIRST_RULE = {}


def first_rule(cl):
    return _FIRST_RULE[cl]


def t0_class_values(arr, st0, rd, P0, mu0):
    """|u / b| at t0 (b = 1, except ||x|| and theta_g) of every class: (N x K) each."""
    r, P, rdig = arr.fault_free(st0, rd)
    sts = class_stats(arr, r, P, rdig, arr.X @ P0, arr.X @ mu0, P0.sum(axis=0))
    out = {}
    for cl in CLASSES:
        u = sts[STAT_OF_CLASS[cl]]
        if cl == "innorm":
            u = u / (1.0 * arr.xn[:, None])
        elif cl == "group":
            u = u / (1.0 * arr.theta_g[rd][None, :])
        out[cl] = np.abs(u)
    return out


def first_array_check(chk, arr, st0, e9, dev, g_min, branch, a, where):
    """The read state rebuilt here against E9's residuals_at on fresh streams (both treatments)."""
    rd_, rr, ri, rin = streams(e9, branch, M, CC, a)
    ar2 = build(e9, dev, g_min, M, CC, rd_, rin, arr.X.shape[0])
    res, gr_read, _ = residuals_at(ar2, dev, st0["t"], M, CC, e9, rr, ri)
    r_pt, _, _ = arr.fault_free(st0, "per_time")
    r_pi, _, _ = arr.fault_free(st0, "per_inference")
    chk.exact("rebuild: read states equal E9 residuals_at (first array of each ensemble, both treatments)",
              np.concatenate([r_pt.ravel(), r_pi.ravel(), [st0["Gr"]]]),
              np.concatenate([res["per_time"].ravel(), res["per_inference"].ravel(), [gr_read]]), where)


def calibrate_full(chk, key, sharing, e9, e11, law, mcs, edges, say, run, rules):
    """Every calibration array at t0, both treatments: theta, histograms, mixture factors, and
    whether the run's c(t) of every sharing variant is a root of the mixture equation."""
    data_name, g_min, _law_name = key
    dev = MODELS[data_name]
    N, K, n_cal = e9.n_mvm, e9.C // M, int(e11.n_cal)
    t0 = law.tg[0]
    out = {"theta": {}, "hcal": {}, "mix": {v: {} for v in sharing}, "target": {}, "root": {v: {} for v in sharing}}
    run_c = {}
    for vname in sharing:
        with np.load(run / "records" / f"{vname}.npz") as Zv:
            run_c[vname] = {(rd, CLASS_OF_KIND[k]): Zv[f"{rd}__{n_}__base_factor"].copy()
                            for rd in READS for n_, _, _, k in rules if k.startswith("mixq")}
    for rd in READS:
        vals = {cl: np.empty((n_cal, N * K)) for cl in CLASSES}
        for a in range(n_cal):
            arr = Array(e9, e11, dev, g_min, e9.branch_cal, e11.branch_extra_cal, a, N, law)
            st0 = arr.read_state(t0)
            arr.set_theta_g(st0, e11.fpr0)
            if a == 0 and rd == READS[0]:
                first_array_check(chk, arr, st0, e9, dev, g_min, e9.branch_cal, a, f"{data_name} cal 0")
            v_ = t0_class_values(arr, st0, rd, arr.pred(t0), arr.mu(t0))
            for cl in CLASSES:
                vals[cl][a] = v_[cl].ravel()
        out["theta"][rd] = {cl: float(np.quantile(vals[cl].ravel(), 1.0 - e11.fpr0)) for cl in CLASSES}
        out["hcal"][rd] = {}
        for cl in CLASSES:
            thr = out["theta"][rd][cl] * edges
            out["hcal"][rd][cl] = np.stack([np.bincount(np.searchsorted(thr, vals[cl][a], side="left"),
                                                        minlength=len(edges) + 1) for a in range(n_cal)])
        out["target"][rd] = {}
        for cl in MIX_CLASSES:
            xs = np.sort(vals[cl].ravel() / out["theta"][rd][cl])
            rho = law.rho_class(cl, rd)
            for vname in sharing:
                c, tgt, g0 = mixture_exact(xs, mcs[vname].s1, rho, e11)
                out["mix"][vname].setdefault(rd, {})[cl] = c
                out["target"][rd][cl] = tgt
                rc = run_c[vname][(rd, cl)]
                ok = bool(rc[0] == 1.0) and all(is_root(g0, tgt, mcs[vname].s1[ti], rho[ti], float(rc[ti]))
                                                for ti in range(1, len(rho)))
                out["root"][vname].setdefault(rd, {})[cl] = ok
                chk.flag("laws: the run's c(t) solves the mixture equation with the exact empirical G0 "
                         "(sign change within 1e-12)", ok, f"{vname} {rd} {cl}")
            del xs
        del vals
    say(f"# calibration ensemble {data_name} g_min {g_min} (laws {key[2]}): {n_cal} arrays rebuilt at t0")
    return out


def calibrate_subset(chk, key, n_sub, e9, e11, law, Z, edges, say, vname):
    """The first calibration arrays at t0: histogram rows at the stored theta."""
    data_name, g_min, _ = key
    dev = MODELS[data_name]
    N = e9.n_mvm
    t0 = law.tg[0]
    for a in range(n_sub):
        arr = Array(e9, e11, dev, g_min, e9.branch_cal, e11.branch_extra_cal, a, N, law)
        st0 = arr.read_state(t0)
        arr.set_theta_g(st0, e11.fpr0)
        if a == 0:
            first_array_check(chk, arr, st0, e9, dev, g_min, e9.branch_cal, a, f"{data_name} cal 0")
        for rd in READS:
            v_ = t0_class_values(arr, st0, rd, arr.pred(t0), arr.mu(t0))
            for cl in CLASSES:
                th = float(Z[f"{rd}__{first_rule(cl)}__theta"])
                h = np.bincount(np.searchsorted(th * edges, v_[cl].ravel(), side="left"), minlength=len(edges) + 1)
                chk.exact("calibration: histogram rows of the first calibration arrays at the stored theta",
                          h, Z[f"{rd}__class_{cl}__hcal"][a].astype(np.int64), f"{vname} {rd} {cl} array {a}")
    say(f"# calibration ensemble {data_name} g_min {g_min} (laws {key[2]}): first {n_sub} arrays rebuilt at t0")


# ----------------------------------------------------------------------------------------
# part 3b: evaluation arrays
# ----------------------------------------------------------------------------------------
def rebuild_eval(chk, vrow, e9, e11, law, bases, theta, Z, n_chk, rules, edges, say):
    vname, dname, g_min, n_eval, branch, _lname = vrow
    dev = MODELS[dname]
    tg = law.tg
    N = e9.n_mvm
    nfull = len(edges) + 1
    pool0 = {(rd, n_): np.zeros((len(tg), nfull)) for rd in READS for n_, *_ in rules}
    poolf = {(rd, n_): np.zeros((len(e11.faults), len(tg), nfull)) for rd in READS for n_, *_ in rules}
    windows = {(rd, cl): tuple(int(x) for x in Z[f"{rd}__class_{cl}__window"]) for rd in READS for cl in CLASSES}
    for a in range(n_chk):
        arr = Array(e9, e11, dev, g_min, branch, int(e11.branch_extra_eval) + (branch - 41), a, N, law)
        for ti, t in enumerate(tg):
            st = arr.read_state(t)
            if ti == 0:
                arr.set_theta_g(st, e11.fpr0)
                if a == 0:
                    first_array_check(chk, arr, st, e9, dev, g_min, branch, a, f"{vname} eval 0")
            chk.rel("rebuild: ratio scales s_K of every K against the records", st["s"], Z["scales"][a, ti],
                    TOL_SCALE, f"{vname} array {a} t/t0={t:g}")
            P_ = arr.pred(t)
            XP, Xmu, Pone = arr.X @ P_, arr.X @ arr.mu(t), P_.sum(axis=0)
            for rd in READS:
                r, P, rdig = arr.fault_free(st, rd)
                vals = rule_values(rules, class_stats(arr, r, P, rdig, XP, Xmu, Pone), st["s"], ti, bases[rd], arr, rd)
                fvals = {}
                for f in e11.faults:
                    rf, Pf, rdf = arr.faulted(st, rd, f)
                    fvals[f] = rule_values(rules, class_stats(arr, rf, Pf, rdf, XP, Xmu, Pone), st["s"], ti,
                                           bases[rd], arr, rd, col=0)
                for name, ro, kc, kind in rules:
                    cl = CLASS_OF_KIND[kind]
                    th = theta[rd][cl]
                    u, b, bf = vals[name]
                    if bf is None:
                        x, thr_ex, thr = np.abs(u), th * b, (th * b) * edges
                        q = u / b
                    else:
                        q = u / bf
                        x, thr_ex, thr = np.abs(q), th, th * edges
                    ex = x > thr_ex
                    pre = f"{rd}__{name}__"
                    w = f"{vname} {rd} {name} array {a} t/t0={t:g}"
                    chk.exact("rebuild: exceedances per group (cnt) of every rule and treatment", ex.sum(axis=0),
                              Z[pre + "cnt"][a, ti], w)
                    chk.exact("rebuild: alarmed inferences (any) of every rule and treatment", int(ex.any(axis=1).sum()),
                              int(Z[pre + "any"][a, ti]), w)
                    chk.scaled("rebuild: sums of u/b and (u/b)^2 per group (s1, s2)",
                               np.concatenate([q.sum(axis=0), (q * q).sum(axis=0)]),
                               np.concatenate([Z[pre + "s1"][a, ti], Z[pre + "s2"][a, ti]]), TOL_SUM, w)
                    j_lo, j_hi = windows[(rd, cl)]
                    hb, hb_ab, full = cells_of(x, thr, j_lo, j_hi, nfull)
                    mb, mb_ab, _ = cells_of(x.max(axis=1), thr, j_lo, j_hi, nfull)
                    pool0[(rd, name)][ti] += full
                    chk.exact("rebuild: stored cells hb, mb and the counts above them",
                              np.concatenate([hb, [hb_ab], mb, [mb_ab]]),
                              np.concatenate([Z[pre + "hb"][a, ti], [Z[pre + "hb_above"][a, ti]],
                                              Z[pre + "mb"][a, ti], [Z[pre + "mb_above"][a, ti]]]).astype(np.int64), w)
                    for fi, f in enumerate(e11.faults):
                        uf, _bs, bff = fvals[f][name]
                        xf = np.abs(uf[:, 0]) if bff is None else np.abs(uf[:, 0] / bff[:, 0])
                        poolf[(rd, name)][fi, ti] += np.bincount(np.searchsorted(thr, xf, side="left"), minlength=nfull)
                        chk.rel("rebuild: detection shares of the four faults (det_<fault>)", float(np.mean(xf > thr_ex)),
                                Z[f"{pre}det_{f}"][a, ti], TOL_REC, f"{w} {f}")
    if n_chk == n_eval:
        for rd in READS:
            for name, *_ in rules:
                pre = f"{rd}__{name}__"
                chk.exact("rebuild: pooled histograms pool0 and poolf (every evaluation array rebuilt)",
                          np.concatenate([pool0[(rd, name)].ravel(), poolf[(rd, name)].ravel()]),
                          np.concatenate([Z[pre + "pool0"].ravel(), Z[pre + "poolf"].ravel()]), f"{vname} {rd} {name}")
    say(f"# {vname}: {n_chk} of {n_eval} evaluation arrays rebuilt, both treatments")


# ----------------------------------------------------------------------------------------
# part 2 and 4: laws and records of one variant
# ----------------------------------------------------------------------------------------
def check_laws_csv(chk, vrow, law, mc, bases, Z, tabs, e9, e11, rules, mix_info, rels, zs, shapes):
    vname, dname, *_ = vrow
    dev = MODELS[dname]
    tg = law.tg
    n_eval = vrow[3]
    N, K = e9.n_mvm, e9.C // M
    n_all = n_eval * N * K
    law_rows = [r for r in tabs.raw["laws"] if r["variant"] == vname]
    by_rule = {(r.get("read", ""), r["rule"], tkey(r["t_rel"])): r for r in law_rows if r.get("es2_quadrature", "") == ""}
    by_t = {tkey(r["t_rel"]): r for r in law_rows if r.get("es2_quadrature", "") != ""}
    ddofs = set()
    rule_cols = ("sigma_law", "sigma_sim", "sigma_sim_se", "mean_sim", "rms_sim", "rel_err", "tolerance", "flag")
    for ti, t in enumerate(tg):
        r = by_t.get(tkey(t))
        if r is None:
            continue
        w = f"{vname} t/t0={t:g}"
        chk.rel("laws.csv: es2_quadrature (E9 law of the law model)", fnum(r["es2_quadrature"]), law.es2q[ti], TOL_LAW, w)
        chk.rel("laws.csv: es2_mc_K* (Monte Carlo, exact reproduction)", [fnum(r[f"es2_mc_K{k}"]) for k in KS],
                mc.es2[ti], TOL_LAW, w)
        se = np.array([fnum(r[f"es2_mc_se_K{k}"]) for k in KS])
        dd = 0 if float(np.max(reldev(se, mc.se[0][ti]))) <= float(np.max(reldev(se, mc.se[1][ti]))) else 1
        chk.rel("laws.csv: es2_mc_se_K* (ddof 0 or 1)", se, mc.se[dd][ti], TOL_LAW, w)
        if ti > 0:
            ddofs.add(dd)
            zs.append(abs(mc.es2[ti, 0] - law.es2q[ti]) / mc.se[dd][ti, 0])
        for rd in READS:
            for name, ro, kc, kind in rules:
                if not kind.startswith("mixq"):
                    continue
                cl = CLASS_OF_KIND[kind]
                mine, tgt, tol = mix_info[rd][cl]
                chk.rel("laws.csv: mix_factor_<rule>_<read> recomputed", fnum(r[f"mix_factor_{name}_{rd}"]), mine[ti],
                        tol, f"{w} {name} {rd}")
                chk.rel("laws.csv: mix_factor_<rule>_<read> equals the base_factor of the records",
                        fnum(r[f"mix_factor_{name}_{rd}"]), Z[f"{rd}__{name}__base_factor"][ti], TOL_REC, f"{w} {name} {rd}")
                chk.rel("laws.csv: mix_target_<rule>_<read> = G0(1)", fnum(r[f"mix_target_{name}_{rd}"]), tgt,
                        TOL_MIX_HIST if tol == TOL_MIX_HIST else TOL_LAW, f"{w} {name} {rd}")
                cf = fnum(r[f"mix_factor_{name}_{rd}"])
                at = abs(cf / e11.mix_c_lo - 1.0) <= 1e-9 or abs(cf / e11.mix_c_hi - 1.0) <= 1e-9
                chk.flag("laws.csv: mix_at_bound_<rule>_<read> (the factor at either end of the range)",
                         int(r[f"mix_at_bound_{name}_{rd}"]) == int(at), f"{w} {name} {rd}")
        chk.flag("laws.csv: reference-cell rows carry no sigma columns, rule rows no es2 columns",
                 all(r.get(c_, "") == "" for c_ in rule_cols), w)
        chk.flag("laws.csv: t_s = t0 t_rel of the data model", abs(fnum(r["t_s"]) - dev.t0_s * t) <= 1e-9 * dev.t0_s * t, w)
    chk.note(f"(info) {vname}: es2_mc_se reproduced with", "ddof " + "/".join(str(x) for x in sorted(ddofs)))
    for rd in READS:
        for name, ro, kc, kind in rules:
            if kind not in LAW_KINDS:
                continue
            cl = CLASS_OF_KIND[kind]
            pre = f"{rd}__{name}__"
            A1 = Z[pre + "s1"].sum(axis=2)
            A2 = Z[pre + "s2"].sum(axis=2)
            mu = A1.sum(0) / n_all
            sd = np.sqrt(np.maximum(A2.sum(0) / n_all - mu ** 2, 0.0))
            mu_j = (A1.sum(0) - A1) / (n_all - N * K)
            sd_j = np.sqrt(np.maximum((A2.sum(0) - A2) / (n_all - N * K) - mu_j ** 2, 0.0))
            se_sd = np.sqrt((n_eval - 1) / n_eval * ((sd_j - sd_j.mean(0)) ** 2).sum(0))
            b = bases[rd][name]
            sig = law.sigma0_class(cl, rd) * b
            sim = b * sd
            shape = (sig / sig[0]) / (sim / sim[0]) - 1.0
            tol = float(e11.law_tol_probe) if cl in ("probe", "refprobe") else float(e9.law_tol_rel)
            for ti, t in enumerate(tg):
                r = by_rule.get((rd, name, tkey(t)))
                if r is None:
                    continue
                w = f"{vname} {rd} {name} t/t0={t:g}"
                chk.rel("laws.csv: sigma_law", fnum(r["sigma_law"]), sig[ti], TOL_LAW, w)
                chk.rel("laws.csv: sigma_sim, sigma_sim_se, mean_sim, rms_sim from the stored sums",
                        [fnum(r["sigma_sim"]), fnum(r["sigma_sim_se"]), fnum(r["mean_sim"]), fnum(r["rms_sim"])],
                        [b[ti] * sd[ti], b[ti] * se_sd[ti], b[ti] * mu[ti], b[ti] * math.sqrt(A2[:, ti].sum() / n_all)],
                        1e-8, w)
                rel = sig[ti] / (b[ti] * sd[ti]) - 1.0
                rels.append((vrow[1] == vrow[5], rel, tol))
                chk.rel("laws.csv: rel_err", fnum(r["rel_err"]), rel, 1e-8, w)
                chk.rel("laws.csv: tolerance (2 % for the probe classes, 5 % otherwise)", fnum(r["tolerance"]), tol,
                        TOL_REC, w)
                chk.flag("laws.csv: flag LAW where |rel_err| > tolerance", (r["flag"] == "LAW") == (abs(rel) > tol), w)
                chk.rel("laws.csv: shape_err = (sigma_law(t) / sigma_law(t0)) / (sigma_sim(t) / sigma_sim(t0)) - 1",
                        fnum(r["shape_err"]), shape[ti], 1e-8, w) if ti > 0 else chk.flag(
                    "laws.csv: shape_err = (sigma_law(t) / sigma_law(t0)) / (sigma_sim(t) / sigma_sim(t0)) - 1",
                    abs(fnum(r["shape_err"])) <= 1e-12, w)
                chk.flag("laws.csv: flag_shape SHAPE where |shape_err| > tolerance",
                         (r["flag_shape"] == "SHAPE") == (abs(shape[ti]) > tol), w)
                shapes.append((vrow[1] == vrow[5], shape[ti], tol))
                es2cols = [c_ for c_ in r if c_.startswith("es2_") or c_.startswith("mix_")]
                chk.flag("laws.csv: reference-cell rows carry no sigma columns, rule rows no es2 columns",
                         all(r[c_] == "" for c_ in es2cols), w)
                chk.flag("laws.csv: t_s = t0 t_rel of the data model",
                         abs(fnum(r["t_s"]) - dev.t0_s * t) <= 1e-9 * dev.t0_s * t, w)


def check_records(chk, vi, vrow, e9, e11, tabs, Z, theta, bases, hist_mix, law, rules, log_e, edges):
    """Part 4 for one variant: weights, q*, replicates, jackknives, intervals, CSV rows."""
    vname, dname, g_min, n_eval, _br, lname = vrow
    tg = law.tg
    dev = MODELS[dname]
    N, K = e9.n_mvm, e9.C // M
    n_cal, B = int(e11.n_cal), int(e9.n_boot)
    level = 1.0 - e11.fpr0
    ci = e9.ci_level
    den = {"fpr": float(N * K), "alarm": float(N)}
    ti_of = {tkey(t): i for i, t in enumerate(tg)}
    mid = e9.hist_bins // 2

    brng = np.random.default_rng(np.random.SeedSequence([e11.seed_base, e11.branch_bootstrap, vi]))
    wc = np.stack([np.bincount(brng.integers(0, n_cal, n_cal), minlength=n_cal) for _ in range(B)])
    we = np.stack([np.bincount(brng.integers(0, n_eval, n_eval), minlength=n_eval) for _ in range(B)]).astype(np.float64)
    chk.exact("records: bootstrap weights regenerated (both stages)",
              np.concatenate([wc.ravel(), we.ravel()]),
              np.concatenate([Z["w_cal"].astype(np.int64).ravel(), Z["w_eval"].astype(np.int64).ravel()]), vname)
    cal_rows = {(r["read"], r["class"]): r for r in tabs.raw["calibration"] if r["variant"] == vname}
    fpr_rows = {(r["read"], r["rule"], tkey(r["t_rel"])): r for r in tabs.raw["fpr"] if r["variant"] == vname}
    est, sb, sjc, sje = {}, {}, {}, {}
    budgets = {}
    cover = []
    for rd in READS:
        qst, qjk = {}, {}
        for cl in CLASSES:
            pre = f"{rd}__class_{cl}__"
            h = Z[pre + "hcal"].astype(np.int64)
            merged = wc.astype(np.float64) @ h.astype(np.float64)      # exact: integer counts below 2^53
            qst[cl] = np.array([quantile_from_hist(hm, log_e, level) for hm in merged])
            tot = h.sum(axis=0)
            qjk[cl] = np.array([quantile_from_hist(tot - h[j], log_e, level) for j in range(n_cal)])
            chk.rel("records: q* and the calibration-jackknife quantiles from the stored histograms",
                    np.concatenate([qst[cl], qjk[cl]]), np.concatenate([Z[pre + "q_star"], Z[pre + "q_jk"]]), TOL_REC,
                    f"{vname} {rd} {cl}")
            qa = np.concatenate([qst[cl], qjk[cl]])
            chk.exact("records: stored-cell window per class (E9 rule)", np.array(window_of(qa, log_e, e9)),
                      Z[pre + "window"].astype(np.int64), f"{vname} {rd} {cl}")
            j_lo, j_hi = (int(x) for x in Z[pre + "window"])
            chk.flag("records: every threshold factor used inside the stored cells",
                     edges[j_lo - 1] < qa.min() and qa.max() <= edges[j_hi + 1], f"{vname} {rd} {cl}")
            # theta against the merged stored histogram: values <= theta at the linear-position quantile
            nv = int(tot.sum())
            pos = level * (nv - 1)
            below = int(tot[:mid + 1].sum())
            chk.flag("calibration: theta is the (1 - FPR0) quantile of the merged stored histogram",
                     math.floor(pos) + 1 <= below <= math.floor(pos) + 2 and nv == n_cal * N * K,
                     f"{vname} {rd} {cl}: {below} values <= theta, position {pos}")
            r = cal_rows.get((rd, cl))
            if r is not None:
                th = theta[rd][cl]
                plo, phi = percentile_interval(qst[cl], ci)
                chk.rel("calibration.csv: theta, interval, factors used, window",
                        [fnum(r["theta"]), fnum(r["theta_ci_lo"]), fnum(r["theta_ci_hi"]), fnum(r["factor_used_lo"]),
                         fnum(r["factor_used_hi"]), fnum(r["window_q_lo"]), fnum(r["window_q_hi"])],
                        [th, th * plo, th * phi, qa.min(), qa.max(), edges[j_lo - 1], edges[j_hi + 1]], TOL_REC,
                        f"{vname} {rd} {cl}")
                chk.flag("calibration.csv: rules of the class and n_cal",
                         r["rules"].split() == [x[0] for x in rules if CLASS_OF_KIND[x[3]] == cl] and int(r["n_cal"]) == n_cal,
                         f"{vname} {rd} {cl}")
        for name, ro, kc, kind in rules:
            cl = CLASS_OF_KIND[kind]
            pre = f"{rd}__{name}__"
            chk.rel("records: theta of every rule equals its class's theta", float(Z[pre + "theta"]), theta[rd][cl],
                    TOL_REC, f"{vname} {rd} {name}")
            if not kind.startswith("mixq"):
                chk.rel("records: base_factor of every rule recomputed from the laws", Z[pre + "base_factor"],
                        bases[rd][name], TOL_LAW, f"{vname} {rd} {name}")
            j_lo, j_hi = (int(x) for x in Z[f"{rd}__class_{cl}__window"])
            k1 = mid + 1 - j_lo
            for met in METRICS:
                h = {"fpr": "hb", "alarm": "mb"}[met]
                cells, above = Z[pre + h], Z[pre + h + "_above"]
                fixed = (Z[pre + "cnt"].sum(axis=-1) if met == "fpr" else Z[pre + "any"]).astype(np.float64)
                chk.exact("records: stored cells give exactly the exceedances at theta (R2 type, all arrays)",
                          above.astype(np.int64) + cells[..., k1:].astype(np.int64).sum(axis=-1), fixed.astype(np.int64),
                          f"{vname} {rd} {name} {met}")
                k = (rd, name, met)
                est[k] = fixed.sum(0) / (n_eval * den[met])
                cb, ins1 = counts_at_q(cells, above, log_e, j_lo, qst[cl])
                boot = np.einsum("bn,bnt->bt", we, cb) / (we.sum(1)[:, None] * den[met])
                del cb
                cj, ins2 = counts_at_q(cells, above, log_e, j_lo, qjk[cl])
                jkc = cj.sum(axis=1) / (n_eval * den[met])
                jke = (fixed.sum(0) - fixed) / ((n_eval - 1) * den[met])
                chk.flag("records: every threshold factor used inside the stored cells", ins1 and ins2,
                         f"{vname} {rd} {name} {met}")
                w = f"{vname} {rd} {name} {met}"
                sb[k], sjc[k], sje[k] = Z[pre + met + "_boot"], Z[pre + met + "_jk_cal"], Z[pre + met + "_jk_eval"]
                chk.rel("records: bootstrap replicates recomputed from the stored cells", boot, sb[k], TOL_REC, w)
                chk.rel("records: calibration and evaluation jackknives recomputed",
                        np.concatenate([jkc.ravel(), jke.ravel()]), np.concatenate([sjc[k].ravel(), sje[k].ravel()]),
                        TOL_REC, w)
                if met == "fpr":
                    for ti in range(len(tg)):
                        lo2, hi2 = bca_interval(boot[:, ti], est[k][ti], [jkc[:, ti], jke[:, ti]], ci)
                        r = fpr_rows.get((rd, name, tkey(tg[ti])))
                        if r is not None:
                            chk.rel("fpr.csv: BCa bounds of the rate from the replicates recomputed here", [lo2, hi2],
                                    [fnum(r["fpr_lo"]), fnum(r["fpr_hi"])], 1e-10, f"{w} t/t0={tg[ti]:g}")
            # pooled histograms against the cells and the detection shares
            p0, pf = Z[pre + "pool0"], Z[pre + "poolf"]
            hb, hb_ab = Z[pre + "hb"], Z[pre + "hb_above"]
            chk.exact("records: pool0 equals the summed cells and counts above, totals N K n_eval",
                      np.concatenate([p0[:, j_lo:j_hi + 2].ravel(), p0[:, j_hi + 2:].sum(axis=1), p0.sum(axis=1)]),
                      np.concatenate([hb.sum(axis=0).ravel(), hb_ab.sum(axis=0), np.full(len(tg), n_eval * N * K)]),
                      f"{vname} {rd} {name}")
            for fi, f in enumerate(e11.faults):
                det = Z[f"{pre}det_{f}"]
                chk.exact("records: poolf above theta equals the detection shares, totals N n_eval",
                          np.concatenate([pf[fi][:, mid + 1:].sum(axis=1), pf[fi].sum(axis=1)]),
                          np.concatenate([np.rint(det.sum(axis=0) * N), np.full(len(tg), n_eval * N)]),
                          f"{vname} {rd} {name} {f}")

        # fpr.csv rows
        for name, ro, kc, kind in rules:
            his = []
            pre = f"{rd}__{name}__"
            for ti, t in enumerate(tg):
                r = fpr_rows.get((rd, name, tkey(t)))
                if r is None:
                    continue
                w = f"{vname} {rd} {name} t/t0={t:g}"
                mine, ref = [], []
                for met in METRICS:
                    k = (rd, name, met)
                    lo, hi = bca_interval(sb[k][:, ti], est[k][ti], [sjc[k][:, ti], sje[k][:, ti]], ci)
                    plo, phi = percentile_interval(sb[k][:, ti], ci)
                    mine += [est[k][ti], lo, hi, plo, phi]
                    ref += [fnum(r[met]), fnum(r[f"{met}_lo"]), fnum(r[f"{met}_hi"]), fnum(r[f"{met}_pct_lo"]),
                            fnum(r[f"{met}_pct_hi"])]
                chk.rel("fpr.csv: rates, BCa and percentile intervals from the stored records", mine, ref, TOL_REC, w)
                sp = spreads(Z[pre + "cnt"][:, ti, :], Z[pre + "s1"][:, ti, :], Z[pre + "s2"][:, ti, :],
                             Z[pre + "any"][:, ti], N)
                chk.rel("fpr.csv: spread columns (E3.1 spreads) from the stored records",
                        [sp[c_] for c_ in sp], [fnum(r[c_]) for c_ in sp], 1e-10, w)
                chk.rel("fpr.csv: theta and base_factor", [fnum(r["theta"]), fnum(r["base_factor"])],
                        [theta[rd][CLASS_OF_KIND[kind]], Z[pre + "base_factor"][ti]], TOL_REC, w)
                meta_ok = (r["model"] == dname and r["law_model"] == lname and fnum(r["g_min"]) == g_min
                           and int(r["m"]) == M and int(r["c"]) == CC and r["readout"] == ro
                           and int(r["ref_cells"]) == kc and r["kind"] == kind and int(r["n_cal"]) == n_cal
                           and int(r["n_eval"]) == n_eval and abs(fnum(r["t_s"]) - dev.t0_s * t) <= 1e-9 * dev.t0_s * t)
                chk.flag("fpr.csv: descriptive columns (models, g_min, m, c, readout, cells, kind, sizes, t_s)", meta_ok, w)
                his.append((fnum(r["fpr_hi"]), max(fnum(r["fpr_hi"]), fnum(r["fpr_pct_hi"])), fnum(r["fpr_lo"])))
                if ti == 0 and name == first_rule(CLASS_OF_KIND[kind]):
                    cover.append((vname, fnum(r["fpr_lo"]), fnum(r["fpr_hi"])))
            budgets[(vname, rd, name)] = (max(x[0] for x in his), max(x[1] for x in his), min(x[2] for x in his)) \
                if his else (math.nan, math.nan, math.nan)

    # contrasts.csv
    pdiff = []
    for r in (x for x in tabs.raw["contrasts"] if x["variant"] == vname):
        ti = ti_of.get(tkey(r["t_rel"]))
        A, Bk = (r["read"], r["rule"], r["metric"]), (r["read"], r["base"], r["metric"])
        if ti is None or A not in sb or Bk not in sb:
            chk.flag("contrasts.csv: rows refer to known treatments, rules, metrics and times", False, str(r)[:80])
            continue
        d = float(est[A][ti] - est[Bk][ti])
        db = sb[A][:, ti] - sb[Bk][:, ti]
        jd = [sjc[A][:, ti] - sjc[Bk][:, ti], sje[A][:, ti] - sje[Bk][:, ti]]
        lo, hi = bca_interval(db, d, jd, ci)
        pb = bca_p(db, d, jd)
        w = f"{vname} {r['read']} {r['rule']}-{r['base']} {r['metric']} t/t0={fnum(r['t_rel']):g}"
        chk.rel("contrasts.csv: a, b, diff from the stored counts", [fnum(r["a"]), fnum(r["b"]), fnum(r["diff"])],
                [est[A][ti], est[Bk][ti], d], TOL_REC, w)
        chk.rel("contrasts.csv: p_bca, the BCa interval inverted at 0 (shared replicates and jackknives)",
                fnum(r["p_bca"]), pb, 1e-10, w)
        if one_sided(db):
            pdiff.append(pb)
        scale = max(abs(est[A][ti]), abs(est[Bk][ti]), 1e-300)
        dl = abs(lo - fnum(r["diff_lo"])) / max(abs(lo), abs(fnum(r["diff_lo"])), 1e-3 * scale)
        dh = abs(hi - fnum(r["diff_hi"])) / max(abs(hi), abs(fnum(r["diff_hi"])), 1e-3 * scale)
        chk.dev("contrasts.csv: BCa interval of the difference from the shared replicates and jackknives",
                max(dl, dh), TOL_REC, w, f"{lo:.12g}, {hi:.12g} vs {r['diff_lo']}, {r['diff_hi']}")
        chk.flag("contrasts.csv and detection.csv: t_s = t0 t_rel",
                 abs(fnum(r["t_s"]) - dev.t0_s * fnum(r["t_rel"])) <= 1e-9 * dev.t0_s * fnum(r["t_rel"]), w)

    # detection.csv
    wsum = we.sum(axis=1)
    lat_n = [int(x) for x in e11.latency_n]
    digital_rules = {x[0] for x in rules if x[3] == "digital"}
    for r in (x for x in tabs.raw["detection"] if x["variant"] == vname):
        ti = ti_of.get(tkey(r["t_rel"]))
        pre = f"{r['read']}__{r['rule']}__"
        if ti is None or f"{pre}det_{r['fault']}" not in Z:
            chk.flag("detection.csv: rows refer to known treatments, rules, faults and times", False, str(r)[:80])
            continue
        fi = list(e11.faults).index(r["fault"])
        det = Z[f"{pre}det_{r['fault']}"][:, ti]
        g0 = Z[pre + "cnt"][:, ti, 0] / N
        lo, hi = percentile_interval(we @ det / wsum, ci)
        p0 = Z[pre + "pool0"][ti]
        pf = Z[pre + "poolf"][fi, ti]
        qm = quantile_from_hist(p0, log_e, level)
        fm = above_from_hist(ctop_of(p0), p0, log_e, qm) / p0.sum()
        dm = above_from_hist(ctop_of(pf), pf, log_e, qm) / pf.sum()
        w = f"{vname} {r['read']} {r['rule']} {r['fault']} t/t0={fnum(r['t_rel']):g}"
        exc = det - g0
        elo, ehi = percentile_interval(we @ exc / wsum, ci)
        inside = bool(edges[0] < qm < edges[-1])
        mine = [det.mean(), lo, hi, g0.mean(), exc.mean(), elo, ehi, est[(r["read"], r["rule"], "fpr")][ti], qm]
        ref = [fnum(r[c_]) for c_ in ("detection", "detection_lo", "detection_hi", "group0_fpr", "excess", "excess_lo",
                                      "excess_hi", "fpr", "matched_factor")]
        if inside:
            mine += [dm, fm]
            ref += [fnum(r["detection_matched"]), fnum(r["fpr_matched"])]
        for n_ in lat_n:
            ld, lg = 1.0 - (1.0 - det) ** n_, 1.0 - (1.0 - g0) ** n_
            mine += [float(np.mean(ld)), float(np.mean(lg)), float(np.mean(ld - lg))]
            ref += [fnum(r[f"detected_within_{n_}"]), fnum(r[f"group0_alarm_within_{n_}"]), fnum(r[f"excess_within_{n_}"])]
        chk.rel("detection.csv: detection, group-0 rate, paired excess with intervals, matched rate, latencies",
                mine, ref, 1e-10, w)
        chk.flag("detection.csv: matched_factor_inside (strictly inside the edges); matched columns empty outside",
                 int(r["matched_factor_inside"]) == int(inside) and
                 (inside or (r["detection_matched"] == "" and r["fpr_matched"] == "")), w)
        appl = 0 if (r["rule"] in digital_rules and r["fault"] in CHECKSUM_FAULTS) else 1
        chk.flag("detection.csv: applicable (0 for the digital rule with a checksum fault)",
                 int(r["applicable"]) == appl, w)
        chk.flag("contrasts.csv and detection.csv: t_s = t0 t_rel",
                 abs(fnum(r["t_s"]) - dev.t0_s * fnum(r["t_rel"])) <= 1e-9 * dev.t0_s * fnum(r["t_rel"]), w)
    return dict(est=est, sb=sb, sjc=sjc, sje=sje, budgets=budgets, cover=cover, pdiff=pdiff, n_con=sum(
        1 for x in tabs.raw["contrasts"] if x["variant"] == vname), B=B)


def holm_of(ps):
    """Holm step-down adjusted p values (cumulative maximum, capped at 1)."""
    order = np.argsort(ps, kind="stable")
    out = np.empty(len(ps))
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def check_primary(chk, tabs, e9, e11, recs, tgs):
    """primary.csv: both read treatments, Holm over every test, the budget columns."""
    pv = e11.primary_variant
    if pv not in recs:
        return
    R_ = recs[pv]
    ti = len(tgs[pv]) - 1
    rows = {(r["read"], r["rule"]): r for r in tabs.raw["primary"]}
    tests = [(rd, rule) for rd in READS for rule in e11.primary_rules]
    ps, vals = [], {}
    for rd, rule in tests:
        A, Bk = (rd, rule, "fpr"), (rd, "band_ratio", "fpr")
        d = float(R_["est"][A][ti] - R_["est"][Bk][ti])
        db = R_["sb"][A][:, ti] - R_["sb"][Bk][:, ti]
        jd = [R_["sjc"][A][:, ti] - R_["sjc"][Bk][:, ti], R_["sje"][A][:, ti] - R_["sje"][Bk][:, ti]]
        lo, hi = bca_interval(db, d, jd, e9.ci_level)
        pb = bca_p(db, d, jd)
        ps.append(pb)
        vals[(rd, rule)] = (d, lo, hi, pb) + tuple(R_["budgets"][(pv, rd, rule)])
    holm = holm_of(ps)
    holm_file = holm_of([fnum(rows[x]["p_bca"]) if x in rows else math.nan for x in tests])
    for i, (rd, rule) in enumerate(tests):
        r = rows.get((rd, rule))
        if r is None:
            continue
        d, lo, hi, pb, ub, ub2, lb = vals[(rd, rule)]
        w = f"{pv} {rd} {rule}"
        chk.rel("primary.csv: diff, BCa interval, bounds over t (BCa, larger of BCa and percentile, smallest lower)",
                [fnum(r["diff"]), fnum(r["diff_lo"]), fnum(r["diff_hi"]), fnum(r["largest_upper_bound_over_t"]),
                 fnum(r["largest_upper_bound_bca_or_percentile"]), fnum(r["smallest_lower_bound_over_t"])],
                [d, lo, hi, ub, ub2, lb], TOL_REC, w)
        chk.rel("primary.csv: p_bca and its Holm adjustment over the eight tests", [fnum(r["p_bca"]), fnum(r["p_holm"])],
                [pb, holm[i]], 1e-10, w)
        chk.rel("primary.csv: p_holm = Holm adjustment of the file's own p_bca", fnum(r["p_holm"]), holm_file[i], TOL_REC, w)
        within = ub <= e9.fpr_budget_ucb
        chk.flag("primary.csv: lower_than_base_at_5pct, within_budget, within_budget_and_not_below",
                 int(r["lower_than_base_at_5pct"]) == int(holm[i] < 0.05 and d < 0)
                 and int(r["within_budget"]) == int(within)
                 and int(r["within_budget_and_not_below"]) == int(within and lb >= e11.fpr_lo), w)
        chk.flag("primary.csv: variant, base and last time point", r["variant"] == pv and r["base"] == "band_ratio"
                 and tkey(r["t_rel"]) == tkey(tgs[pv][-1]), w)


# ----------------------------------------------------------------------------------------
# part 6: R0 type against E9 records
# ----------------------------------------------------------------------------------------
def find_e9_run(e9, e11, smoke):
    cands = []
    root = REPO / "results" / "E9"
    if not smoke and E9_FORMAL.exists():
        cands.append(E9_FORMAL)
    if root.exists():
        cands += [p for p in sorted(root.iterdir()) if p.is_dir() and p not in cands]
    for p in cands:
        cfgp = p / "config.json"
        if not cfgp.exists() or not (p / "records").exists():
            continue
        try:
            q = json.loads(cfgp.read_text(encoding="utf-8"))["plan"]["e9"]
        except (KeyError, ValueError):
            continue
        same = (q.get("n_mvm") == e9.n_mvm and q.get("n_cal") == e11.n_cal and q.get("law_rows") == e9.law_rows
                and all(q.get(k) == getattr(e9, k) for k in ("seed_base", "branch_cal", "branch_eval", "law_seed",
                                                              "R", "C", "w_sigma", "g_ref", "fpr0", "horizon_s")))
        if same:
            return p
    return None


def check_r0(chk, run_e9, run_dir, variants):
    for v in variants:
        vname, dname, g_min, n_eval, branch, lname = v
        if branch != 41 or dname != lname or vname not in ("hermes1", "hermes2", "pcmlike", "hermes1_gmin0"):
            continue
        p = run_e9 / "records" / f"{vname}_m16_c1.npz"
        if not p.exists():
            chk.note(f"(note) R0 type, {vname}", f"{relpath(p)} not present")
            continue
        E = np.load(p)
        Z = np.load(run_dir / "records" / f"{vname}.npz")
        n = min(n_eval, E["s_eval"].shape[0])
        if n < n_eval:
            chk.note(f"(note) R0 type, {vname}", f"E9 record has {n} arrays; the first {n} compared")
        chk.rel("R0 type: ratio scale s_1 equals E9", Z["scales"][:n, :, 0], E["s_eval"][:n, :, 0], TOL_REC, vname)
        for rd in READS:
            for ro in ("direct", "ratio"):
                tag = f"{ro}_{rd}"
                w = f"{vname} {rd} band_{ro}"
                pre = f"{rd}__band_{ro}__"
                chk.exact("R0 type: band_direct/band_ratio counts per array, group and t equal E9 (both treatments)",
                          Z[pre + "cnt"][:n].astype(np.int64), E[f"{tag}_cnt_band"][:n].astype(np.int64), w)
                chk.exact("R0 type: band_direct/band_ratio alarmed inferences equal E9",
                          Z[pre + "any"][:n].astype(np.int64), E[f"{tag}_any_band"][:n].astype(np.int64), w)
                chk.rel("R0 type: theta0 and rho equal E9",
                        np.concatenate([[float(Z[pre + "theta"])], Z[pre + "base_factor"]]),
                        np.concatenate([[float(E[f"{tag}_theta0"])], E[f"{tag}_rho"]]), TOL_REC, w)


# ----------------------------------------------------------------------------------------
# run log
# ----------------------------------------------------------------------------------------
def find_log(run, stamp):
    out_root = run.resolve().parent
    root = out_root.parent.parent if out_root.parent.name.lower() == "results" else out_root.parent
    return root / "logs" / "E11" / f"E11_{stamp}.log"


def check_log(chk, log_path, budgets, covers, rels, zs, shapes, e9, e11, rules):
    if not log_path.exists():
        chk.note("(note) run log", f"{relpath(log_path)} not found; the log summaries are not compared")
        return
    text = log_path.read_text(encoding="utf-8")
    keys = []
    for (v, rd, name) in budgets:
        if (v, rd) not in keys:
            keys.append((v, rd))
    for v, rd in keys:
        b = {name: budgets[(v, rd, name)] for (v_, rd_, name) in budgets if (v_, rd_) == (v, rd)}
        names = [n for n in b if b[n][0] <= e9.fpr_budget_ucb]
        n_both = sum(1 for n in b if b[n][1] <= e9.fpr_budget_ucb)
        low = [n for n in names if b[n][2] < e11.fpr_lo]
        m = re.search(rf"budget criterion, {re.escape(v)}, read noise {rd} \(.*?\): (\d+) of (\d+) rules(?:: ([^;\n]*))?; "
                      r"(\d+) with the larger of the BCa and percentile bounds; within budget but with a lower bound "
                      r"below [0-9.]+: ([^\n]*)", text)
        if not m:
            chk.flag("run log: budget criterion per variant and treatment recomputed", False, f"{v} {rd}: line not found")
            continue
        listed = [x.strip() for x in (m.group(3) or "").split(",") if x.strip()]
        lows = [x.strip() for x in m.group(5).split(",") if x.strip() and x.strip() != "none"]
        chk.flag("run log: budget criterion per variant and treatment recomputed",
                 int(m.group(1)) == len(names) and listed == names and int(m.group(2)) == len(rules)
                 and int(m.group(4)) == n_both and lows == low,
                 f"{v} {rd}: log {m.group(1)} ({', '.join(listed)}), {m.group(4)}, low ({', '.join(lows)}); recomputed "
                 f"{len(names)} ({', '.join(names)}), {n_both}, low ({', '.join(low)})")
    a_ = (1 - e9.ci_level) / 2
    for v in dict.fromkeys(c[0] for c in covers):
        cv = [(lo, hi) for v_, lo, hi in covers if v_ == v]
        above = sum(1 for lo, hi in cv if lo > e11.fpr0)
        below = sum(1 for lo, hi in cv if hi < e11.fpr0)
        m = re.search(rf"coverage at t0, {re.escape(v)} \(.*?\): (\d+) of (\d+) above it \(P\(X >= \d+\) = ([0-9.]+)"
                      r"[^)]*\), (\d+) below it \(P = ([0-9.]+)\)", text)
        chk.flag("run log: coverage at t0 per variant (every class and treatment) recomputed",
                 bool(m) and int(m.group(1)) == above and int(m.group(2)) == len(cv) and int(m.group(4)) == below
                 and abs(float(m.group(3)) - binom_tail(above, len(cv), a_)) <= 6e-4
                 and abs(float(m.group(5)) - binom_tail(below, len(cv), a_)) <= 6e-4,
                 f"{v}: log {m.groups() if m else 'line not found'}, recomputed {above}/{len(cv)}/{below}")
    for label, own in (("laws of the data model", True), ("laws of another model", False)):
        sel = [(abs(x), tol) for o, x, tol in rels if o == own]
        m = re.search(rf"law check, {label}: \|sigma_law / sigma_sim - 1\| median ([0-9.]+), max ([0-9.]+), (\d+) of (\d+) "
                      r"rows above their tolerance; shape \|rho_law / rho_sim - 1\| median ([0-9.]+), max ([0-9.]+), "
                      r"(\d+) rows above", text)
        sh = [(abs(x), tol) for o, x, tol in shapes if o == own]
        if sel:
            a = np.array([x for x, _ in sel])
            nab = sum(1 for x, tol in sel if x > tol)
            sa = np.array([x for x, _ in sh])
            nsh = sum(1 for x, tol in sh if x > tol)
            chk.flag("run log: law-check summaries (level and shape: median, max, rows above tolerance) recomputed",
                     bool(m) and abs(float(m.group(1)) - np.median(a)) <= 6e-5 and abs(float(m.group(2)) - a.max()) <= 6e-5
                     and int(m.group(3)) == nab and int(m.group(4)) == len(sel)
                     and abs(float(m.group(5)) - np.median(sa)) <= 6e-5 and abs(float(m.group(6)) - sa.max()) <= 6e-5
                     and int(m.group(7)) == nsh,
                     f"{label}: log {m.groups() if m else 'line not found'}, recomputed "
                     f"{np.median(a):.4f}/{a.max():.4f}/{nab}/{len(sel)}; shape {np.median(sa):.4f}/{sa.max():.4f}/{nsh}")
    m = re.search(r"reference-cell law: .*?K = 1: max ([0-9.]+)", text)
    if zs:
        chk.flag("run log: largest |E[s^2] Monte Carlo - quadrature| / standard error (K = 1) recomputed",
                 bool(m) and abs(float(m.group(1)) - max(zs)) <= 6e-3,
                 f"log {m.group(1) if m else 'line not found'}, recomputed {max(zs):.3f}")
    for rd in READS:
        for rule in e11.primary_rules:
            chk.flag("run log: a primary-claim line for every primary rule and read treatment",
                     re.search(rf"primary claim, {re.escape(e11.primary_variant)}, read noise {rd}, .*?: "
                               rf"{re.escape(rule)} - band_ratio", text) is not None, f"{rd} {rule}")
    chk.note("(info) K = 1: |E[s^2] Monte Carlo - quadrature| / standard error",
             f"max {max(zs):.2f} over the variants and t > t0" if zs else "none")


# ----------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="E11 R3 independent check of one run directory.")
    ap.add_argument("--run", required=True, help="run directory, e.g. results/E11/<runstamp>")
    ap.add_argument("--n-eval-main", type=int, default=10, help="evaluation arrays rebuilt for hermes1 and hermes1_fresh")
    ap.add_argument("--n-eval-other", type=int, default=3, help="evaluation arrays rebuilt for each other variant")
    ap.add_argument("--n-cal-main", type=int, default=10,
                    help="calibration arrays rebuilt where the ensemble is not rebuilt in full (main variants)")
    ap.add_argument("--n-cal-other", type=int, default=3,
                    help="calibration arrays rebuilt where the ensemble is not rebuilt in full (other variants)")
    ap.add_argument("--all-eval", action="store_true", help="rebuild every evaluation array")
    ap.add_argument("--cal", choices=("auto", "all", "main"), default="auto",
                    help="calibration ensembles rebuilt in full: every one (all), the main model's (main), or "
                         "auto = all for a smoke run and main for a full run")
    args = ap.parse_args(argv)

    run = Path(args.run).resolve()
    cj = json.loads((run / "config.json").read_text(encoding="utf-8"))
    plan = cj.get("plan", {})
    smoke = bool(plan.get("smoke", False))
    e9 = Plan(plan["e9"])
    e11 = Plan(plan["e11"])
    variants = [tuple(v) for v in plan["variants"]]
    rules = [tuple(r) for r in plan["rules"]]
    for cl in CLASSES:
        _FIRST_RULE[cl] = next(r[0] for r in rules if CLASS_OF_KIND.get(r[3]) == cl)
    out_lines = []

    def say(line, keep=False):
        print(line, flush=True)
        if keep:
            out_lines.append(line)

    say(f"# E11 R3 independent check of {relpath(run)} (runstamp {cj.get('runstamp', run.name)}, smoke={smoke}; "
        f"{len(variants)} variants, {len(rules)} rules, read treatments {', '.join(plan.get('reads', []))})", keep=True)
    chk = Checker()
    check_plan(chk, cj, plan, smoke)
    tabs = Tabs(run)
    chk.flag("files: every output file present", not tabs.missing, ", ".join(tabs.missing))
    check_partials(chk, run, tabs, variants)
    tgs = {v[0]: t_grid(MODELS[v[1]], e9) for v in variants}
    check_rowsets(chk, tabs, variants, tgs, e11, rules)
    check_overhead(chk, tabs, e9, e11, rules)

    edges = edges_of(e9)
    log_e = np.log(edges)
    laws, mcs = {}, {}
    for vi, v in enumerate(variants):
        lk = (v[5], v[2], tuple(tgs[v[0]]))
        if lk not in laws:
            laws[lk] = LawModel(MODELS[v[5]], v[2], e9, e11, tgs[v[0]])
        mcs[v[0]] = RefMC(MODELS[v[5]], vi, e9, e11, tgs[v[0]])
    say("# laws and reference-cell Monte Carlo computed")

    cal_cache = {}
    recs, budgets, covers, rels, zs, shapes, notes_eval, notes_cal = {}, {}, [], [], [], [], [], []
    pdiffs, n_con, b_boot = [], 0, int(e9.n_boot)
    for vi, v in enumerate(variants):
        vname, dname, g_min, n_eval, branch, lname = v
        law = laws[(lname, g_min, tuple(tgs[vname]))]
        rec_path = run / "records" / f"{vname}.npz"
        if not rec_path.exists():
            continue
        Z = dict(np.load(rec_path))
        chk.rel("records: t_rel equal the time grid of the protocol", Z["t_rel"], np.array(tgs[vname]), TOL_REC, vname)
        chk.rel("records: log_edges equal the E9 cells (log of edges_of)", Z["log_edges"], log_e, TOL_REC, vname)
        key = (dname, g_min, lname)
        sharing = [x[0] for x in variants if (x[1], x[2], x[5]) == key]
        cal_all = args.cal == "all" or (args.cal == "auto" and smoke)
        if (cal_all or vname == "hermes1") and key not in cal_cache:
            cal_cache[key] = calibrate_full(chk, key, sharing, e9, e11, law, mcs, edges, say, run, rules)
        mix_info = {rd: {} for rd in READS}
        if key in cal_cache:
            C_ = cal_cache[key]
            theta = C_["theta"]
            for rd in READS:
                for cl in CLASSES:
                    chk.exact("calibration: histograms of every class, treatment and calibration array (full rebuild)",
                              C_["hcal"][rd][cl], Z[f"{rd}__class_{cl}__hcal"].astype(np.int64), f"{vname} {rd} {cl}")
                for cl in MIX_CLASSES:
                    mix_info[rd][cl] = (C_["mix"][vname][rd][cl], C_["target"][rd][cl], TOL_MIX)
            # counts with the run's c(t) where it is a root of the equation (ties of a small ensemble),
            # else with the own bisection
            mix_use = {rd: {} for rd in READS}
            for rd in READS:
                for cl in MIX_CLASSES:
                    rule_m = next(r[0] for r in rules if r[3].startswith("mixq") and CLASS_OF_KIND[r[3]] == cl)
                    mix_use[rd][cl] = (Z[f"{rd}__{rule_m}__base_factor"].copy() if C_["root"][vname][rd][cl]
                                       else mix_info[rd][cl][0])
            hist_mix = False
            notes_cal.append(f"{vname} all {e11.n_cal}")
        else:
            theta = {rd: {cl: float(Z[f"{rd}__{first_rule(cl)}__theta"]) for cl in CLASSES} for rd in READS}
            n_sub = min(args.n_cal_main if vname in MAIN_VARIANTS else args.n_cal_other, int(e11.n_cal))
            calibrate_subset(chk, key, n_sub, e9, e11, law, Z, edges, say, vname)
            notes_cal.append(f"{vname} first {n_sub}")
            mix_use = {rd: {} for rd in READS}
            for rd in READS:
                for cl in MIX_CLASSES:
                    h = Z[f"{rd}__class_{cl}__hcal"].astype(np.int64).sum(axis=0)
                    c, tgt = mixture_hist(h, log_e, mcs[vname].s1, law.rho_class(cl, rd), e11)
                    mix_info[rd][cl] = (c, tgt, TOL_MIX_HIST)
                    rule_m = next(r[0] for r in rules if r[3].startswith("mixq") and CLASS_OF_KIND[r[3]] == cl)
                    mix_use[rd][cl] = Z[f"{rd}__{rule_m}__base_factor"].copy()   # the run's c(t), checked below
            hist_mix = True
        bases = {rd: base_factors(rules, law, mcs[vname], {cl: mix_info[rd][cl][0] for cl in MIX_CLASSES}, rd)
                 for rd in READS}
        bases_cnt = {rd: base_factors(rules, law, mcs[vname], mix_use[rd], rd) for rd in READS}
        worst = 0.0
        for rd in READS:
            for name, ro, kc, kind in rules:
                if kind.startswith("mixq"):
                    cl = CLASS_OF_KIND[kind]
                    chk.rel("laws: c(t) of every mixture rule and treatment against the records" +
                            (" (stored histograms)" if hist_mix else " (exact empirical G0)"),
                            mix_info[rd][cl][0], Z[f"{rd}__{name}__base_factor"], mix_info[rd][cl][2],
                            f"{vname} {rd} {name}")
                    worst = max(worst, float(np.max(reldev(mix_info[rd][cl][0], Z[f"{rd}__{name}__base_factor"]))))
        chk.note(f"(info) {vname}: c(t), largest relative difference to the run",
                 f"{'stored histograms' if hist_mix else 'exact empirical G0'} {worst:.1e}")
        check_laws_csv(chk, v, law, mcs[vname], bases, Z, tabs, e9, e11, rules, mix_info, rels, zs, shapes)
        n_chk = n_eval if args.all_eval else min(n_eval, args.n_eval_main if vname in MAIN_VARIANTS else args.n_eval_other)
        rebuild_eval(chk, v, e9, e11, law, bases_cnt, theta, Z, n_chk, rules, edges, say)
        notes_eval.append(f"{vname} {n_chk} of {n_eval}")
        out = check_records(chk, vi, v, e9, e11, tabs, Z, theta, bases, hist_mix, law, rules, log_e, edges)
        budgets.update(out["budgets"])
        covers += out["cover"]
        pdiffs += out["pdiff"]
        n_con += out["n_con"]
        b_boot = out["B"]
        if vname == e11.primary_variant:
            recs[vname] = out
        del Z
        if not any((x[1], x[2], x[5]) == key for x in variants[vi + 1:]):
            cal_cache.pop(key, None)
        say(f"# {vname}: records checked")
    chk.note("(note) arrays rebuilt (both treatments)", "evaluation, every t: " + "; ".join(notes_eval) +
             ". calibration, t0: " + "; ".join(notes_cal))
    chk.note("(info) contrasts.csv rows with every replicate on one side of 0 (p_bca rests on the clipped share)",
             f"{len(pdiffs)} of {n_con}" + (f"; their p_bca {min(pdiffs):.4g} to {max(pdiffs):.4g} (1/B = {1.0 / b_boot:g})"
                                            if pdiffs else ""))
    sh_own = [abs(x) for o, x, tol in shapes if o]
    sh_oth = [abs(x) for o, x, tol in shapes if not o]
    chk.note("(info) laws.csv shape error |shape_err|, laws of the data model / of another model",
             f"max {max(sh_own):.4f} / {max(sh_oth) if sh_oth else float('nan'):.4f}; rows above tolerance "
             f"{sum(1 for o, x, tol in shapes if o and abs(x) > tol)} / {sum(1 for o, x, tol in shapes if not o and abs(x) > tol)}"
             if sh_own else "none")
    check_primary(chk, tabs, e9, e11, recs, tgs)
    check_log(chk, find_log(run, cj.get("runstamp", run.name)), budgets, covers, rels, zs, shapes, e9, e11, rules)
    run_e9 = find_e9_run(e9, e11, smoke)
    if run_e9 is None:
        chk.note("(note) R0 type against E9 records", "no E9 run with the same calibration ensemble, inferences and law")
    else:
        chk.note("(note) R0 type against E9 records", relpath(run_e9))
        check_r0(chk, run_e9, run, variants)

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
