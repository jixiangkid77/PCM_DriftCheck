#!/usr/bin/env python3
"""E9.2 check R3: an independent check of one E9.2 run.

Written from experiments/E9.2/E9_2_protocol.md, the rule definitions of experiments/E8.3/E8_3_protocol.md, the
plan (experiments/E9.2/E9_2_config.py, E9_config.py, E11_config.py and the run's config.json) and the
modules the protocol names: E11's array_stats, build_laws and bca_p
(experiments/E11/E11_false_alarm_control.py, unchanged), E9's streams and t_grid_of, the cells and
interval helpers of experiments/E3.1/E3_1_backtest_scale.py and the library. The E9.2 experiment code and
the E8.3 module it reuses are neither read nor imported, and their hashes are not compared here
(the run's own R4 covers them).

Checks (one run directory, full or smoke; every size is read from the run's plan):
  1  plan and files: the plan of config.json against E9_2_config, E9_config, E11_config and the
     constants of the protocol (a smoke run: its reduced sizes against the smoke sizes, listed as a
     note); the hashed inputs of the run equal the files now; every output present;
     partial/<configuration>.json rows equal to the CSV rows; the row set of every CSV;
  2  calibration rebuilt from every calibration array (E11's array_stats over the grid, branch 31,
     extra draws 71), once per read-noise treatment: theta0, the age table theta(t) of both readouts,
     theta_p, the four EWMA thresholds, sigma_p0, the CUSUM h for k = 0.35, 1.0 and 0.1 (bisection
     with its bracket); the stored calibration histograms of every class and of the age table, the
     CUSUM calibration counts on the h grid; against the records, calibration.csv, fpr.csv and the log;
  3  statistics of every rule and readout rebuilt for the first --n-eval evaluation arrays (every
     array of a smoke run, 20 otherwise) of every configuration at every t: exceedances per group,
     alarmed inferences, the sums s1 and s2 of the signed statistic, the stored cells and the counts
     above them, the CUSUM counts on the h grid, the pooled cells, the pooled CUSUM counts on the
     matched grid and the window-count histograms (exactly where every array is rebuilt, else the
     rebuilt arrays as a lower bound), the direct CUSUM runs of R2 against the interpolated grid,
     and R1 (r - u equal to x-bar times one value per group, x from E9's input stream);
  4  fault detection rebuilt for every trial whose array is among the rebuilt ones (every fault,
     fault time, readout, rule and state): the trial positions and groups, the per-trial rates of
     the faulty and the fault-free stream, the first alarms, the randomized window power and the
     matched-rate detection;
  5  from the stored records: the bootstrap weights (regenerated), the replicate and jackknife
     factors and h, the stored-cell windows, every replicate and jackknife rate, the cells exact at
     every threshold, every row of fpr.csv, contrasts.csv, detection.csv, det_contrasts.csv,
     calibration.csv and primary.csv (Holm over ten, all present and finite); the budget, primary,
     calibration, per-configuration, row-count, R0, R1, R2 and R4 lines of the run log (a missing
     log fails), and the 'ok' entries of the partial files;
  6  R0: the identities at t0 from the records, and for a full run band and probe of both readouts
     of the ensemble hermes1 against E11's pinned records (counts, alarmed inferences, thresholds,
     the ratio scale and the detection rates of E11's four faults at the fault time points).

Readings of the protocol where it leaves a choice (confirmed on a smoke run, whose records were
reproduced exactly, wherever a smoke run can tell them apart; with 100 trials on 12 arrays every
array holds trials, so the jackknife over the arrays holding trials and the one over every array
coincide there):
  - laws: build_laws(0, E11's hermes1 variant, E9 and E11 of the plan, the run's grid); rho of
    band_ratio / band_direct and rho_p of probe_ratio / probe_direct of the read-noise treatment;
    sigma_p0 = sig_abs of probe_direct at t0 (for both readouts);
  - statistics: array_stats over the run's grid (a smoke run uses its reduced grid), r and z from
    band_direct and band_ratio (z = s r, s = scale[1]), u from probe_direct, the ratio probe
    statistic s u; calibration arrays with branch 31 and extra draws 71, the evaluation ensembles
    with extra draws 81 + (branch - 41); x-bar P0 per inference and group = r(t0) - u(t0);
  - CUSUM at t0 (calibration): x = u(t0) / sigma_p0; cusum_t0: (z - x-bar P0) / sigma_p0;
    cusum_band: ((z - x-bar P0) / sigma_p0) / rho(t); the probe CUSUM rules: s_c u / (sigma_p0
    rho_p(t)), one division; h the smallest bisection point at most FPR0 (exp of the upper end);
  - EWMA: own implementation of E8's estimator (starts at the stream mean, three circular passes,
    the state before inference n on the last pass); thresholds compared at 1e-12 (relative), since
    summation orders differ; onset: from the healthy state before inference 0 of the last pass, one
    pass over the faulty stream; steady: the estimator on the faulty stream; the pooled estimator
    is fed the mean over the K groups of z^2 with the faulty group's z^2 replaced;
  - sums s1, s2 of the records: of the statistic over its threshold (z / threshold for the
    constants and the band, s_c u / threshold for the probe, (z / sqrt(v)) / k for the EWMA rules)
    and of the CUSUM input x_n itself;
  - stored cells: E3.1's cells of the statistic at the threshold times the log-spaced edges; the
    window of a rule is E3.2's window rule over every replicate and jackknife factor of the
    calibration entries the rule uses at any t (and 1); hb/mb the window cells of every value and
    of the maximum over the groups of an inference, with the counts above them;
  - bootstrap weights: SeedSequence([seed_base, 92, ensemble index]), blocks (every calibration
    replicate, then every evaluation replicate), integers(0, n, n) and bincount;
  - fault positions: for every offset fault in the order of the fault table, four vectors of
    n_trials draws integers(0, bound, n_trials) from SeedSequence([seed_base, 93, ensemble index]):
    array (index in the evaluation ensemble), row, column (a data column in [0, C) for data offsets,
    the group of the checksum column in [0, K) for checksum offsets), sign (0: +1); the offset is
    e = sign d; E11's faults have one trial per evaluation array (group 0);
  - fault statistics: E11's faults from array_stats (faulty residual of band_direct, the probe read
    with the fault present of probe_direct = steady); onset probe statistic u + (r_fault - r) for
    every fault; for the offsets r_fault = r + delta r and the steady statistic onset - x-bar delta P;
  - replicates of the age-table rules from the cells of the entry used at t; CUSUM: the weighted
    calibration counts on the 41-point grid, the first grid point whose count is at most FPR0 times
    the weight sum times N K, log-linear between it and the point before; evaluation counts linear
    in log h between neighbouring grid points;
  - matched factor: quantile_from_hist of the pooled fault-free cells at 1 - FPR0, empty unless
    strictly inside (1/4, 4); CUSUM: the first of the 33 points h 2^(j/4) whose pooled count is at
    most FPR0 n N K, linear in log count and log h before it (a count of 0 there gives the point
    before), empty when the first point is already at most or the last above;
  - count rule: k* the smallest k >= 1 whose share of fault-free windows with at least k alarms is
    at most window_alpha, gamma = (window_alpha - share(>= k*)) / share(= k* - 1); window power of a
    stream: the mean over its windows of 1, gamma or 0;
  - first alarm: 0-based index, N when there is none; "within n": index < n; latencies empty for
    steady;
  - detection intervals: replicates are trial means with each trial weighted by the stage-2 weight
    of its array, percentile 95 %; the excess minus the band's in integer alarm counts per trial,
    rint(N pf) - rint(N ph) minus the band's, divided by N at the end, its BCa with the jackknife
    over the evaluation arrays that hold trials, its p value E11's bca_p; P1 the same for the
    per-trial difference of the randomized window power at n = 10 (direct records; the ratio
    records are checked equal at t0), with the jackknife over the arrays holding trials, or over
    every evaluation array where only that reproduces a claim (counted); P2 and P4 are the
    contrasts.csv rows of the false-alarm rate at the last t; Holm over the ten p values;
  - R1: per array, t, group and treatment the least-squares value P of r - u = x-bar P over the
    inferences; the largest |r - u - x-bar P| over the largest |x-bar P| at most 1e-9;
  - R2 direct runs: on the first r2_arrays evaluation arrays (where rebuilt), the exceedances
    pooled over them and their groups at the smallest and the largest bootstrap h against the
    interpolated grid, |interp - direct| / max(direct, 1), largest over rules, readouts and t;
  - BCa and p values are first recomputed as they stand; where they differ, replicate values within
    1e-12 of the estimate or of 0 may count as below, tie or above (both computations round
    differently), the row passes if one resolution reproduces it, and such rows are counted in an
    (info) line; a row with more than 200 such replicates is tie-dominated and only its estimate is
    checked to lie in the replicates' range.

Usage (from the repository root):
  python3 -B experiments/E9.2/independent/e92_check.py --run results/E9.2/<runstamp> [--n-eval N] [--log FILE]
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
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import NormalDist  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]

from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.provenance import present_names, same_version  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import E11Config, READS as E11_READS, VARIANTS as E11_VARIANTS  # noqa: E402
from E9_2_config import (CONFIGURATIONS as PLAN_CONFS, ENSEMBLES as PLAN_ENSEMBLES,  # noqa: E402
                         FAULTS as PLAN_FAULTS, READOUTS as PLAN_READOUTS, READS as PLAN_READS,
                         RULES as PLAN_RULES, E92Config)
from E3_1_backtest_scale import (bca_interval, edges_of, hist_counts, percentile_interval,  # noqa: E402
                                 quantile_from_hist, spreads)
from E9_measured_statistics import streams, t_grid_of, window_top  # noqa: E402
from E11_false_alarm_control import array_stats, bca_p, build_laws  # noqa: E402

# ----------------------------------------------------------------------------------------
# what the protocol fixes
# ----------------------------------------------------------------------------------------
MODEL, G_MIN, M_, C_ = "hermes1", 0.05, 16, 1
T_GRID_FULL = tuple(float(10 ** k) for k in range(7))
FPR0 = 0.01
READOUTS = ("ratio", "direct")
READS = ("per_time", "per_inference")
PROTOCOL_ENSEMBLES = (("hermes1", 41, 500), ("hermes1_new", 44, 1000))
PROTOCOL_RULES = (
    ("const_t0", "const"), ("const_eol", "const"), ("const_age", "const"), ("const_age_prev", "const"),
    ("const_age_next", "const"), ("band", "band"), ("probe", "probe"),
    ("ewma_g6", "ewma"), ("ewma_g10", "ewma"), ("ewma_p6", "ewma"), ("ewma_p10", "ewma"),
    ("cusum_t0", "cusum"), ("cusum_band", "cusum"), ("cusum_probe", "cusum"), ("cusum_probe_k1", "cusum"),
    ("cusum_probe_k01", "cusum"),
)
E11_FAULTS = ("checksum_column_open", "data_column_open", "checksum_device_stuck", "data_device_stuck")
PROTOCOL_FAULTS = tuple((f, "e11", 0.0) for f in E11_FAULTS) + (
    ("data_offset_1", "data_offset", 1.0), ("data_offset_3", "data_offset", 3.0),
    ("checksum_offset_0.1", "checksum_offset", 0.1), ("checksum_offset_0.3", "checksum_offset", 0.3),
    ("checksum_offset_1", "checksum_offset", 1.0),
)
OFFSET_KINDS = ("data_offset", "checksum_offset")
STATES = {**{n: ("static",) for n in ("const_t0", "const_eol", "const_age", "const_age_prev", "const_age_next",
                                       "band")},
          **{n: ("onset", "steady") for n in ("probe", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10",
                                               "cusum_probe", "cusum_probe_k1", "cusum_probe_k01")},
          "cusum_t0": ("onset",), "cusum_band": ("onset",)}
# the calibration class of every threshold rule (the age-table rules use the table's entries)
CLASS_OF = {"const_t0": "plain", "band": "plain", "probe": "probe",
            "ewma_g6": "ewma_g6", "ewma_g10": "ewma_g10", "ewma_p6": "ewma_p6", "ewma_p10": "ewma_p10"}
CLASSES = ("plain", "probe", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10")
CUSUM_K = {"cusum_t0": "k", "cusum_band": "k", "cusum_probe": "k", "cusum_probe_k1": "k1", "cusum_probe_k01": "k01"}
K_LABEL = {"k": "0.35", "k1": "1", "k01": "0.1"}
T0_THRESHOLD_RULES = tuple(r for r, _ in PROTOCOL_RULES if r not in ("const_eol", "const_age_next"))
PROTOCOL_E92 = dict(m=16, c=1, ewma_shifts=[6, 10], ewma_passes=3, cusum_k=0.35, cusum_k_large=1.0,
                    cusum_k_small=0.1, h_lo=0.8, h_hi=1.25, n_h=41, hm_exp=[-8, 24, 4], h_bisect=50, h_min=0.3,
                    h_max=200.0, r2_tol=0.02, seed_base=20261230, branch_bootstrap=92, branch_fault=93,
                    latency_n=[10, 100, 1000], window_n=[10, 100], window_alpha=0.01, primary_ensemble=1,
                    smoke_branch=43, r0_e11_run="20261220_1107")
PROTOCOL_E92_FULL = dict(n_cal=500, n_trials=1000, r2_arrays=20, fault_t=[1.0, 10.0, 100.0, 10000.0, 1000000.0])
PROTOCOL_E9 = dict(R=128, C=128, fpr0=0.01, branch_cal=31, branch_eval=41, hist_lo=0.25, hist_hi=4.0,
                   hist_bins=2048, window_lo=0.9, window_hi=1.1, ci_level=0.95, fpr_budget_ucb=0.015)
PROTOCOL_E9_FULL = dict(n_mvm=2000, n_boot=2000)
PROTOCOL_E11 = dict(m=16, c=1, fpr0=0.01, branch_extra_cal=71, branch_extra_eval=81, faults=list(E11_FAULTS))
SIGMA_P0 = {"per_time": 0.186, "per_inference": 0.241}    # the protocol's values, three decimals
# the reduced sizes of a smoke run
SMOKE = {"e9": dict(n_mvm=300, n_boot=200, law_rows=40000),
         "e11": dict(n_group_cal=300, n_ref_mc=20000, law_rows=40000),
         "e92": dict(n_cal=40, n_trials=100, fault_t=[1.0, 10000.0], r2_arrays=12)}
SMOKE_T = [1.0, 10.0, 100.0, 10000.0, 1000000.0]
SMOKE_ENSEMBLES = [("hermes1", 41, 12), ("hermes1_new", 43, 12)]
OUTPUTS = ("config.json", "fpr.csv", "contrasts.csv", "detection.csv", "det_contrasts.csv", "calibration.csv",
           "primary.csv")
CODE_NOT_READ = ("experiments/E9.2/E9_2_measured_rules.py", "experiments/E8.3/E8_3_rule_comparison.py")
THIS_SCRIPT = "experiments/E9.2/independent/e92_check.py"
R0_E11 = "results/E11/{run}/records/hermes1.npz"
PRIMARY = tuple((trt, c, ro) for trt in READS for c, ro in (("P1", "both"), ("P2", "ratio"), ("P4", "ratio"),
                                                              ("P2", "direct"), ("P4", "direct")))
PRIMARY_RULE = {"P2": "cusum_probe", "P4": "const_age"}
P1_FAULT = "checksum_offset_0.3"

TOL_REC = 1e-12       # values recomputed from the records (relative, or scaled to the block)
TOL_SUM = 1e-10       # sums of the signed statistic (scaled to the largest |value| of the block)
TOL_K = 1e-12         # EWMA k and quantiles of other summation orders (relative)
TOL_H = 1e-9          # CUSUM h from 50 bisection steps (relative)
TOL_TIE = 1e-12       # replicate values this close (relative) to the estimate or to 0 are near ties
MAX_NEAR = 200        # rows with more near ties are tie-dominated (their BCa and p are not compared)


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
        with np.errstate(invalid="ignore"):
            d = np.abs(mine - ref).ravel() / (scale if scale > 0 else 1.0)
        d = np.where(np.isnan(mine.ravel()) & np.isnan(ref.ravel()), 0.0, d)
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

    def failed(self, prefix):
        return any(it["bad"] for name, it in self.items.items() if name.startswith(prefix))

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


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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


def window_rule(q_all, log_e, lo_min, hi_min):
    """The stored-cell window of E3.2: at least [lo_min, hi_min], widened to every factor."""
    lo = min(lo_min, float(np.min(q_all)))
    hi = max(hi_min, float(np.max(q_all)))
    j_lo = max(int(np.searchsorted(log_e, np.log(lo), side="left")) - 1, 1)
    j_hi = min(int(np.searchsorted(log_e, np.log(hi), side="left")), len(log_e) - 2)
    return j_lo, j_hi


def exceed_q(ctw, cells, log_e, j_lo, qs):
    """Exceedances at q times the stored threshold for every q: (n, T, len(qs)), and whether every q
    lies inside the stored cells. ctw = window_top(cells, above); log-linear split inside a cell."""
    lq = np.log(np.asarray(qs, dtype=float))
    j = np.searchsorted(log_e, lq, side="left") - 1          # e[j] < q <= e[j+1]
    k = j + 1 - j_lo
    W = cells.shape[-1]
    inside = bool(np.all((k >= 0) & (k <= W - 1)))
    kk = np.clip(k, 0, W - 1)
    jj = np.clip(j, 0, len(log_e) - 2)
    part = (log_e[jj + 1] - lq) / (log_e[jj + 1] - log_e[jj])
    return ctw[:, :, kk + 1] + part[None, None, :] * cells[:, :, kk], inside


def interp_grid(H, lf, f):
    """Counts H[..., j] on the log grid lf, linear in log h, at the factors f: (..., len(f))."""
    lq = np.log(np.asarray(f, dtype=float))
    j = np.clip(np.searchsorted(lf, lq, side="right") - 1, 0, len(lf) - 2)
    fr = (lq - lf[j]) / (lf[j + 1] - lf[j])
    return H[..., j] + fr * (H[..., j + 1] - H[..., j])


def h_from_counts(cnt, tgt, lf, loglog=False):
    """The log-grid factor where the counts (non-increasing on the grid) fall to tgt: the first point
    at most tgt, linear in log h (and in log count with loglog) before it; None when the first point
    is already at most or the last above."""
    cnt = np.asarray(cnt, dtype=float)
    if cnt[0] <= tgt or cnt[-1] > tgt:
        return None
    j = int(np.argmax(cnt <= tgt))
    if loglog:
        if cnt[j] <= 0.0:
            return float(np.exp(lf[j - 1]))
        fr = (math.log(cnt[j - 1]) - math.log(tgt)) / (math.log(cnt[j - 1]) - math.log(cnt[j]))
    else:
        fr = (cnt[j - 1] - tgt) / (cnt[j - 1] - cnt[j])
    return float(np.exp(lf[j - 1] + fr * (lf[j] - lf[j - 1])))


def kstar_of(hist, alpha):
    """Randomized count rule: the smallest k whose share of windows with at least k alarms is at most
    alpha, gamma = (alpha - share(>= k)) / share(= k - 1), and share(>= k)."""
    hist = np.asarray(hist, dtype=np.int64)
    tot = int(hist.sum())
    tail = np.concatenate([np.cumsum(hist[::-1])[::-1], [0]])     # tail[k] = windows with >= k alarms
    for k in range(1, len(tail)):
        if tail[k] <= alpha * tot:
            return k, (alpha - tail[k] / tot) / (hist[k - 1] / tot), tail[k] / tot
    return len(tail) - 1, math.nan, 0.0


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


def ewma_prev(x, shift, passes):
    """E8's estimator along the last axis: starts at the stream mean and runs `passes` circular passes
    of v <- v + 2^-shift (x - v); returns the state before every sample on the last pass."""
    a = 2.0 ** (-int(shift))
    xt = np.ascontiguousarray(np.moveaxis(x, -1, 0))
    v = xt.mean(axis=0)
    out = np.empty_like(xt)
    passes = int(passes)
    for p_ in range(passes):
        last = p_ == passes - 1
        for i in range(xt.shape[0]):
            if last:
                out[i] = v
            v = v + a * (xt[i] - v)
    return np.moveaxis(out, 0, -1)


def ewma_from(x, v0, shift):
    """One pass of the same filter over x (..., N) from the state v0 (...): the state before every sample."""
    a = 2.0 ** (-int(shift))
    xt = np.ascontiguousarray(np.moveaxis(x, -1, 0))
    out = np.empty_like(xt)
    v = np.array(v0, dtype=float, copy=True)
    for i in range(xt.shape[0]):
        out[i] = v
        v = v + a * (xt[i] - v)
    return np.moveaxis(out, 0, -1)


def cusum_run(xt, k, hh, keep=()):
    """Two-sided CUSUM with restart over xt (N, *S) in inference order, for thresholds hh broadcastable
    to (H, *S) and reference values k broadcastable to (H, *S). S+ = max(0, (S+ + x) - k),
    S- = max(0, (S- - x) - k), alarm when S+ > h or S- > h, both reset to 0. Returns the alarm counts
    (H, *S), the alarmed counts over the last axis (H, *S[:-1]) and the alarm sequences (N, *S) of the
    threshold indices in keep."""
    hh = np.asarray(hh, dtype=float)
    H = hh.shape[0]
    shp = (H,) + xt.shape[1:]
    sp = np.zeros(shp)
    sm = np.zeros(shp)
    cnt = np.zeros(shp, np.int64)
    anyc = np.zeros(shp[:-1], np.int64)
    seqs = {i: np.zeros(xt.shape, bool) for i in keep}
    for n in range(xt.shape[0]):
        xn = xt[n]
        sp += xn
        sp -= k
        np.maximum(sp, 0.0, out=sp)
        sm -= xn
        sm -= k
        np.maximum(sm, 0.0, out=sm)
        al = (sp > hh) | (sm > hh)
        cnt += al
        anyc += al.any(axis=-1)
        for i in keep:
            seqs[i][n] = al[i]
        np.putmask(sp, al, 0.0)
        np.putmask(sm, al, 0.0)
    return cnt, anyc, seqs


def window_hist(al, n):
    S, N, K = al.shape
    w = al.reshape(S, N // n, n, K).sum(axis=2)
    return np.bincount(w.ravel(), minlength=n + 1)


def window_power(al, n, ks, gam):
    """Randomized window power of every stream: mean over its windows of 1 (count >= k*), gamma
    (count = k* - 1), 0 otherwise."""
    w = al.reshape(al.shape[0], al.shape[1] // n, n).sum(axis=-1)
    return np.where(w >= ks, 1.0, np.where(w == ks - 1, gam, 0.0)).mean(axis=-1)


def trial_metrics(al, ks10, ks100, N):
    first = np.where(al.any(axis=-1), np.argmax(al, axis=-1), N)
    return al.mean(axis=-1), first, window_power(al, 10, *ks10), window_power(al, 100, *ks100)


def replicate_means(X, arr, n_eval, we, drop_empty=False):
    """Trial means (columns of X) with each trial weighted by the stage-2 weight of its array, and the
    leave-one-array-out jackknife (every evaluation array, or only those holding trials)."""
    S = np.zeros((n_eval, X.shape[1]))
    np.add.at(S, arr, X)
    c = np.bincount(arr, minlength=n_eval).astype(np.float64)
    R = (we @ S) / (we @ c)[:, None]
    J = (S.sum(axis=0)[None, :] - S) / (c.sum() - c)[:, None]
    if drop_empty:
        J = J[c > 0]
    return X.mean(axis=0), R, J


# ----------------------------------------------------------------------------------------
# BCa and p values with the near ties of two summation orders
# ----------------------------------------------------------------------------------------
def _acc(jackknives):
    num, den = 0.0, 0.0
    for jk in jackknives:
        n = len(jk)
        u = (n - 1) * (jk.mean() - jk)
        num += float((u ** 3).sum()) / n ** 3
        den += float((u ** 2).sum()) / n ** 2
    return num / (6.0 * den ** 1.5) if den > 0 else 0.0


def _bca_from(boot, frac, acc, level):
    nd = NormalDist()
    B = len(boot)
    z0 = nd.inv_cdf(min(max(frac, 0.5 / B), 1.0 - 0.5 / B))
    out = []
    for z_a in (nd.inv_cdf((1 - level) / 2), nd.inv_cdf((1 + level) / 2)):
        adj = nd.cdf(z0 + (z0 + z_a) / (1.0 - acc * (z0 + z_a)))
        out.append(float(np.percentile(boot, 100 * adj)))
    return out


def _p_from(B, frac, p0, acc):
    nd = NormalDist()
    z0 = nd.inv_cdf(min(max(frac, 0.5 / B), 1.0 - 0.5 / B))
    w = nd.inv_cdf(min(max(p0, 0.5 / B), 1.0 - 0.5 / B)) - z0
    if 1.0 + acc * w <= 0.0:
        return 1.0 / B
    lev = nd.cdf(w / (1.0 + acc * w) - z0)
    return float(min(max(2.0 * min(lev, 1.0 - lev), 1.0 / B), 1.0))


class TieStats:
    def __init__(self):
        self.n = 0
        self.via_ties = 0
        self.dominated = 0
        self.p1_all_arrays = 0
        self.by_table = {}


def bca_ok(boot, est, jks, level, ref_lo, ref_hi, ref_p, tol=1e-10):
    """(interval ok, p ok, resolved through near ties, tie-dominated) of a BCa row against the run's."""
    boot = np.asarray(boot, dtype=float)
    lo, hi = bca_interval(boot, est, jks, level)
    p = bca_p(boot, est, jks) if ref_p is not None else None
    scale = max(float(np.max(np.abs(boot))) if boot.size else 0.0, abs(est), abs(ref_lo), abs(ref_hi), 1e-300)

    def close(a, b):
        return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol * max(scale, 1e-4)

    def closep(a, b):
        return abs(a - b) <= 1e-9 * max(abs(b), 1e-300) or abs(a - b) <= 1e-12

    ok_i = close(lo, ref_lo) and close(hi, ref_hi)
    ok_p = True if ref_p is None else closep(p, ref_p)
    via = dom = False
    if not (ok_i and ok_p):
        B = len(boot)
        t = TOL_TIE * max(scale, 1.0)
        n_lt = int(np.sum(boot < est - t))
        n_near = int(np.sum(np.abs(boot - est) <= t))
        m_lt = int(np.sum(boot < -t))
        m_near = int(np.sum(np.abs(boot) <= t))
        if n_near > MAX_NEAR or m_near > MAX_NEAR:
            inside = float(np.min(boot)) - t <= est <= float(np.max(boot)) + t
            return inside, inside, False, True, (lo, hi, p)
        acc = _acc(jks)
        fracs = [(n_lt + j / 2.0) / B for j in range(2 * n_near + 1)]
        if not ok_i:
            for fr in fracs:
                a, b = _bca_from(boot, fr, acc, level)
                if close(a, ref_lo) and close(b, ref_hi):
                    ok_i = True
                    break
        if not ok_p:
            p0s = [(m_lt + j / 2.0) / B for j in range(2 * m_near + 1)]
            for fr in fracs:
                if any(closep(_p_from(B, fr, p0, acc), ref_p) for p0 in p0s):
                    ok_p = True
                    break
        via = ok_i and ok_p
    return ok_i, ok_p, via, dom, (lo, hi, p)


def compare_bca(chk, name, boot, est, jks, level, ref_lo, ref_hi, ref_p, ties, where, tol=1e-10, name_p=None):
    """BCa interval (and p value when ref_p is not None) against the run's, with near-tie resolutions."""
    ties.n += 1
    ok_i, ok_p, via, dom, (lo, hi, p) = bca_ok(boot, est, jks, level, ref_lo, ref_hi, ref_p, tol)
    if dom:
        ties.dominated += 1
        chk.flag(name + " (tie-dominated rows: estimate inside the replicates' range)", ok_i, where)
        return
    if via:
        ties.via_ties += 1
        tab = name.split(":")[0]
        ties.by_table[tab] = ties.by_table.get(tab, 0) + 1
    chk.flag(name, ok_i, f"{where}: [{lo:.10g}, {hi:.10g}] vs [{ref_lo:.10g}, {ref_hi:.10g}]")
    if ref_p is not None:
        chk.flag(name_p or (name + ": p value"), ok_p, f"{where}: {p:.10g} vs {ref_p:.10g}")


# ----------------------------------------------------------------------------------------
# plan, files, tables
# ----------------------------------------------------------------------------------------
class Plan:
    def __init__(self, run):
        self.run = run
        self.cj = json.loads((run / "config.json").read_text(encoding="utf-8"))
        p = self.cj["plan"]
        self.raw = p
        self.e9 = from_plan(E9Config, p["e9"])
        self.e11 = from_plan(E11Config, p["e11"])
        self.e92 = from_plan(E92Config, p["e92"])
        self.t_grid = [float(t) for t in p["t_grid"]]
        self.ensembles = [(str(n), int(b), int(k)) for n, b, k in p["ensembles"]]
        self.confs = [(int(e), str(trt)) for e, trt in p["configurations"]]
        self.rules = [tuple(r) for r in p["rules"]]
        self.faults = [(str(f), str(k), float(d)) for f, k, d in p["faults"]]
        self.smoke = bool(p.get("smoke", self.cj.get("cli_args", {}).get("smoke", False)))
        self.N = int(self.e9.n_mvm)
        self.K = int(self.e9.C) // M_
        self.T = len(self.t_grid)
        self.B = int(self.e9.n_boot)
        self.n_cal = int(self.e92.n_cal)
        self.fault_ti = [self.t_grid.index(float(t)) for t in self.e92.fault_t if float(t) in self.t_grid]
        self.primary = int(self.e92.primary_ensemble)


def conf_tag(P, ei, trt):
    return f"{P.ensembles[ei][0]}__{trt}"


def check_plan(chk, P):
    e9, e11, e92 = P.e9, P.e11, P.e92
    chk.flag("plan: rules equal the protocol's table and E9_2_config.RULES",
             P.rules == list(PROTOCOL_RULES) and tuple(tuple(r) for r in PLAN_RULES) == PROTOCOL_RULES)
    chk.flag("plan: faults equal the protocol's list and E9_2_config.FAULTS",
             P.faults == list(PROTOCOL_FAULTS) and tuple(tuple(f) for f in PLAN_FAULTS) == PROTOCOL_FAULTS)
    chk.flag("plan: readouts ratio and direct, read-noise treatments per_time and per_inference (E9_2, E11)",
             tuple(PLAN_READOUTS) == READOUTS and tuple(PLAN_READS) == READS and tuple(E11_READS) == READS)
    chk.flag("plan: E9_2_config.ENSEMBLES and CONFIGURATIONS equal the protocol's",
             tuple(tuple(x) for x in PLAN_ENSEMBLES) == PROTOCOL_ENSEMBLES
             and tuple(tuple(x) for x in PLAN_CONFS) == tuple((e, trt) for e in range(2) for trt in READS))
    chk.flag("plan: configurations of config.json, each ensemble with both read-noise treatments",
             P.confs == [(e, trt) for e in range(len(P.ensembles)) for trt in READS] and len(P.ensembles) == 2)
    v = E11_VARIANTS[0]
    chk.flag("plan: E11's main model (hermes1, g_min 0.05, branch 41, the laws of hermes1)",
             v[0] == MODEL and v[1] == MODEL and v[2] == G_MIN and v[4] == 41 and v[5] == MODEL)
    chk.flag("plan: geometry R = C = 128, m = 16, c = 1, K = 8", e9.R == 128 and e9.C == 128 and e92.m == M_
             and e92.c == C_ and e11.m == M_ and e11.c == C_ and P.K == 8)
    reduced = []
    for key, cls in (("e92", E92Config), ("e9", E9Config), ("e11", E11Config)):
        ref = jnorm(dataclasses.asdict(cls()))
        got = P.raw[key]
        diff = sorted(k for k in set(ref) | set(got) if ref.get(k) != got.get(k))
        allowed = tuple(SMOKE[key]) if P.smoke else ()
        bad = [k for k in diff if k not in allowed]
        chk.flag(f"plan: {key} of config.json equals its config module (smoke sizes aside)", not bad, ", ".join(bad))
        reduced += [f"{key}.{k} {got.get(k)}" for k in diff if k in allowed]
    chk.flag("plan: config.json 'config' equals the plan's e92", jnorm(P.cj.get("config")) == P.raw["e92"])
    for k, val in PROTOCOL_E92.items():
        chk.flag("plan: E9.2 constants of the protocol", jnorm(P.raw["e92"].get(k)) == jnorm(val), k)
    for k, val in PROTOCOL_E9.items():
        chk.flag("plan: E9 constants of the protocol (geometry, FPR0, branches, cells, level, budget)",
                 jnorm(P.raw["e9"].get(k)) == jnorm(val), k)
    for k, val in PROTOCOL_E11.items():
        chk.flag("plan: E11 constants of the protocol (m, c, FPR0, extra-draw branches, faults of group 0)",
                 jnorm(P.raw["e11"].get(k)) == jnorm(val), k)
    dev = MODELS[MODEL]
    if P.smoke:
        chk.note("(note) smoke run: reduced sizes", "; ".join(reduced) + f"; t grid {P.t_grid}; ensembles "
                 f"{P.ensembles}")
        for key, d in SMOKE.items():
            for k, val in d.items():
                chk.flag("plan: smoke sizes equal the smoke sizes of the run (n_mvm 300, n_boot 200, law rows 40000, "
                         "n_group_cal 300, n_ref_mc 20000, n_cal 40, n_trials 100, fault_t (1, 1e4), r2_arrays 12)",
                         jnorm(P.raw[key].get(k)) == jnorm(val), f"{key}.{k}")
        chk.flag("plan: smoke time grid [1, 10, 1e2, 1e4, 1e6], inside E9's grid",
                 P.t_grid == SMOKE_T and all(t in t_grid_of(dev, e9) for t in P.t_grid))
        chk.flag("plan: smoke ensembles (hermes1 branch 41, hermes1_new smoke branch 43, 12 arrays each)",
                 P.ensembles == SMOKE_ENSEMBLES and SMOKE_ENSEMBLES[1][1] == e92.smoke_branch)
    else:
        for k, val in PROTOCOL_E92_FULL.items():
            chk.flag("plan: E9.2 sizes of the protocol (full run)", jnorm(P.raw["e92"].get(k)) == jnorm(val), k)
        for k, val in PROTOCOL_E9_FULL.items():
            chk.flag("plan: E9 sizes of the protocol (full run: N = 2000, 2000 replicates)",
                     jnorm(P.raw["e9"].get(k)) == jnorm(val), k)
        chk.flag("plan: time grid 10^0 ... 10^6 (E9's grid of hermes1)",
                 P.t_grid == list(T_GRID_FULL) and t_grid_of(dev, e9) == list(T_GRID_FULL))
        chk.flag("plan: ensembles equal the protocol's (hermes1 branch 41, 500; hermes1_new branch 44, 1000)",
                 [tuple(x) for x in P.ensembles] == list(PROTOCOL_ENSEMBLES))
    chk.flag("plan: fault times on the time grid, t0 first", len(P.fault_ti) == len(P.e92.fault_t) and len(P.fault_ti) > 0
             and P.t_grid[0] == 1.0 and P.fault_ti[0] == 0)
    chk.flag("plan: the windows divide the stream (N multiple of every n)",
             all(P.N % int(n) == 0 for n in P.e92.window_n))
    chk.flag("plan: primary claims on the second ensemble (hermes1_new)", P.primary == 1)


def check_hashes(chk, P):
    """Every hashed input of the run, except the code not read here and this script, has the hash
    recorded at the start of the run."""
    rec = present_names(P.cj.get("input_sha256", {}))
    bad, n = [], 0
    for k, v in rec.items():
        if k in CODE_NOT_READ or k == THIS_SCRIPT:
            continue
        n += 1
        if not same_version(REPO, k, v):
            bad.append(k)
    chk.flag("files: hashed inputs of the run (plan, protocol, E8.3/E11/E10/E9/E3.2/E3.1/E3/E1 modules, library) "
             "equal the files or a version of them in the history", n > 0 and not bad, ", ".join(bad) or "none recorded")
    for need in ("experiments/E9.2/E9_2_config.py", "experiments/E9.2/E9_2_protocol.md", "experiments/E11/E11_false_alarm_control.py",
                 "experiments/E11/E11_config.py", "experiments/E9/E9_measured_statistics.py",
                 "experiments/E9/E9_config.py",
                 "experiments/E3.1/E3_1_backtest_scale.py", "experiments/E10/E10_detection_bound.py",
                 "experiments/E10/E10_config.py",
                 "experiments/E8.3/E8_3_config.py", "src/pcm_drift/devices.py", "src/pcm_drift/measured_model.py"):
        chk.flag("files: the inputs used here are among the run's hashed inputs", need in rec, need)
    for need in CODE_NOT_READ:
        chk.flag("files: the experiment code and the E8.3 module are among the run's hashed inputs", need in rec, need)
    mine = sha256(Path(__file__))
    chk.note("(note) check script hash at the start of the run",
             "none (the script did not exist)" if rec.get(THIS_SCRIPT) is None else
             ("equal to this script" if rec.get(THIS_SCRIPT) == mine else "differs from this script"))


class Tabs:
    """The CSV outputs, indexed by their keys."""

    def __init__(self, run):
        self.missing = [n for n in OUTPUTS if not (run / n).exists()]
        self.raw = {n: (read_csv(run / f"{n}.csv") if (run / f"{n}.csv").exists() else [])
                    for n in ("fpr", "contrasts", "detection", "det_contrasts", "calibration", "primary")}
        cf = lambda r: (r["ensemble"], r["read_noise"])  # noqa: E731
        self.fpr = {cf(r) + (r["rule"], r["readout"], tkey(r["t_rel"])): r for r in self.raw["fpr"]}
        self.con = {cf(r) + (r["readout"], r["rule"], r["metric"], tkey(r["t_rel"])): r for r in self.raw["contrasts"]}
        self.det = {cf(r) + (r["fault"], r["readout"], r["rule"], r["state"], tkey(r["t_rel"])): r
                    for r in self.raw["detection"]}
        self.dco = {cf(r) + (r["fault"], r["readout"], r["rule"], r["state"], tkey(r["t_rel"])): r
                    for r in self.raw["det_contrasts"]}
        self.cal = {cf(r) + (r["class"], r["readout"], tkey(r["t_rel"])): r for r in self.raw["calibration"]}
        self.dups = {n: len(self.raw[n]) - len(d) for n, d in (("fpr", self.fpr), ("contrasts", self.con),
                                                               ("detection", self.det), ("det_contrasts", self.dco),
                                                               ("calibration", self.cal))}


def cal_classes(P):
    out = [(c, "both", 1.0) for c in CLASSES]
    for ro in READOUTS:
        out += [("age_table", ro, t) for t in P.t_grid]
    out += [(f"cusum_h_k{K_LABEL[kk]}", "both", 1.0) for kk in ("k", "k1", "k01")]
    out += [("sigma_p0", "both", 1.0)]
    return out


def check_files_and_rows(chk, P, tabs):
    run = P.run
    chk.flag("files: every output present (config.json and the six CSV files)", not tabs.missing,
             ", ".join(tabs.missing))
    tags = [conf_tag(P, e, trt) for e, trt in P.confs]
    for tag in tags:
        chk.flag("files: records/<configuration>.npz and partial/<configuration>.json of every configuration",
                 (run / "records" / f"{tag}.npz").exists() and (run / "partial" / f"{tag}.json").exists(), tag)
    for n, d in tabs.dups.items():
        chk.flag("tables: no duplicate keys", d == 0, n)
    tg = [tkey(t) for t in P.t_grid]
    ft = [tkey(P.t_grid[i]) for i in P.fault_ti]
    names = [r[0] for r in P.rules]
    cks = [(P.ensembles[e][0], trt) for e, trt in P.confs]
    exp_f = {c + (rn, ro, t) for c in cks for rn in names for ro in READOUTS for t in tg}
    exp_c = {c + (ro, rn, met, t) for c in cks for ro in READOUTS for rn in names if rn != "band"
             for met in ("fpr", "alarm") for t in tg}
    exp_d = {c + (fl[0], ro, rn, st, t) for c in cks for fl in P.faults for ro in READOUTS for rn in names
             for st in STATES[rn] for t in ft}
    exp_k = {c + (cl, ro, tkey(t)) for c in cks for cl, ro, t in cal_classes(P)}
    for n, got, exp in (("fpr.csv", tabs.fpr, exp_f), ("contrasts.csv", tabs.con, exp_c),
                        ("detection.csv", tabs.det, exp_d), ("det_contrasts.csv", tabs.dco, exp_d),
                        ("calibration.csv", tabs.cal, exp_k)):
        chk.flag("tables: row set of every CSV (configurations x rules x readouts x t, faults x states, classes)",
                 set(got) == exp, f"{n}: {len(set(got) - exp)} extra, {len(exp - set(got))} missing")
    chk.flag("tables: primary.csv has the ten claims in the protocol's order",
             [(r["read_noise"], r["claim"], r["readout"].split(" ")[0]) for r in tabs.raw["primary"]] == list(PRIMARY))
    sv = lambda v: "" if v is None or v == "" else str(v)  # noqa: E731
    for e, trt in P.confs:
        tag = conf_tag(P, e, trt)
        p = run / "partial" / f"{tag}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for jk, n in (("fpr", "fpr"), ("contrasts", "contrasts"), ("detection", "detection"),
                      ("det_contrasts", "det_contrasts"), ("cal", "calibration")):
            rows = [r for r in tabs.raw[n] if (r["ensemble"], r["read_noise"]) == (P.ensembles[e][0], trt)]
            js = d.get(jk, [])
            same = len(js) == len(rows) and all(set(a) <= set(b) and {k: sv(a.get(k)) for k in b} == dict(b)
                                                for a, b in zip(js, rows))
            chk.flag("files: partial/<configuration>.json rows equal the CSV rows", same, f"{tag} {jk}")


# ----------------------------------------------------------------------------------------
# laws and the statistics of E11's array_stats
# ----------------------------------------------------------------------------------------
def laws_of(P):
    """E11's laws of hermes1 on the run's grid; per read-noise treatment rho, rho_p of both readouts and
    sigma_p0."""
    lw = build_laws(0, E11_VARIANTS[0], P.e9, P.e11, P.t_grid)
    out = {}
    for trt in READS:
        out[trt] = {"rho": {"ratio": np.asarray(lw["base"][("band_ratio", trt)], float),
                            "direct": np.asarray(lw["base"][("band_direct", trt)], float)},
                    "rhop": {"ratio": np.asarray(lw["base"][("probe_ratio", trt)], float),
                             "direct": np.asarray(lw["base"][("probe_direct", trt)], float)},
                    "sp0": float(lw["sig_abs"][("probe_direct", trt)][0])}
    return lw, out


def run_array(P, dev, lw, a, branch, branch_x):
    """array_stats of one array over the run's grid: per t the statistics, the fault statistics and s."""
    for ti, out, outf, scale in array_stats(P.e9, P.e11, dev, G_MIN, M_, C_, a, branch, branch_x, P.t_grid, lw):
        yield ti, out, outf, float(scale[1])


def calibrate(chk, P, dev, lw, law, trt, say):
    """Every threshold of a read-noise treatment from the calibration arrays (one pass over the grid)."""
    e9, e11, e92 = P.e9, P.e11, P.e92
    nc, N, K, T = P.n_cal, P.N, P.K, P.T
    edges = edges_of(e9)
    r = np.empty((nc, T, N, K))
    s = np.empty((nc, T))
    u0 = np.empty((nc, N, K))
    for a in range(nc):
        for ti, out, outf, sc in run_array(P, dev, lw, a, e9.branch_cal, e11.branch_extra_cal):
            r[a, ti] = out[("band_direct", trt)][0]
            s[a, ti] = sc
            if ti == 0:
                u0[a] = out[("probe_direct", trt)][0]
            if a == 0:
                chk.flag("statistics: array_stats gives z = s r (band_ratio) and s u (probe_ratio), the laws as factors",
                         np.array_equal(out[("band_ratio", trt)][0], sc * out[("band_direct", trt)][0])
                         and np.array_equal(out[("probe_ratio", trt)][0], sc * out[("probe_direct", trt)][0])
                         and out[("band_direct", trt)][1] == law["rho"]["direct"][ti]
                         and out[("band_ratio", trt)][1] == law["rho"]["ratio"][ti]
                         and out[("probe_direct", trt)][1] == law["rhop"]["direct"][ti]
                         and out[("probe_ratio", trt)][1] == law["rhop"]["ratio"][ti], f"{trt} t index {ti}")
    c = {"age": {ro: np.zeros(T) for ro in READOUTS}, "age_hcal": {}, "s_t0": s[:, 0].copy()}
    for ro in READOUTS:
        hc = np.empty((nc, T, len(edges) + 1), np.int64)
        for ti in range(T):
            az = np.abs(s[:, ti, None, None] * r[:, ti]) if ro == "ratio" else np.abs(r[:, ti])
            th = float(np.quantile(az, 1.0 - FPR0))
            c["age"][ro][ti] = th
            for a in range(nc):
                hc[a, ti] = hist_counts(az[a], th * edges)
            del az
        c["age_hcal"][ro] = hc
    r0 = r[:, 0].copy()
    del r
    c["theta0"] = float(np.quantile(np.abs(r0), 1.0 - FPR0))
    c["thp"] = float(np.quantile(np.abs(u0), 1.0 - FPR0))
    hcal = {"plain": np.stack([hist_counts(np.abs(r0[a]), c["theta0"] * edges) for a in range(nc)]),
            "probe": np.stack([hist_counts(np.abs(u0[a]), c["thp"] * edges) for a in range(nc)])}
    z2 = r0 * r0
    c["k"] = {}
    for sh in e92.ewma_shifts:
        vg = ewma_prev(np.transpose(z2, (0, 2, 1)), int(sh), int(e92.ewma_passes))
        st = np.abs(r0) / np.sqrt(np.transpose(vg, (0, 2, 1)))
        del vg
        nm = f"ewma_g{sh}"
        c["k"][nm] = float(np.quantile(st, 1.0 - FPR0))
        hcal[nm] = np.stack([hist_counts(st[a], c["k"][nm] * edges) for a in range(nc)])
        vp = ewma_prev(z2.mean(axis=2), int(sh), int(e92.ewma_passes))
        st = np.abs(r0) / np.sqrt(vp[:, :, None])
        nm = f"ewma_p{sh}"
        c["k"][nm] = float(np.quantile(st, 1.0 - FPR0))
        hcal[nm] = np.stack([hist_counts(st[a], c["k"][nm] * edges) for a in range(nc)])
        del st, vp
    del z2, r0
    c["hcal"] = hcal
    # CUSUM at t0: x = u(t0) / sigma_p0 (the three rules with k = 0.35 coincide there)
    sp0 = law["sp0"]
    c["sp0"] = sp0
    xt = np.ascontiguousarray(np.transpose(u0 / sp0, (1, 0, 2)))
    del u0
    tot = nc * N * K
    lf = np.linspace(np.log(e92.h_lo), np.log(e92.h_hi), int(e92.n_h))
    c["h"], c["bracket"], c["cal_counts"] = {}, {}, {}
    for kk, kv in (("k", float(e92.cusum_k)), ("k1", float(e92.cusum_k_large)), ("k01", float(e92.cusum_k_small))):
        def rate(h):
            return float(cusum_run(xt, kv, np.array([[[h]]]))[0].sum()) / tot
        c["bracket"][kk] = (rate(e92.h_min), rate(e92.h_max))
        lo, hi = math.log(e92.h_min), math.log(e92.h_max)
        for _ in range(int(e92.h_bisect)):
            mid = 0.5 * (lo + hi)
            if rate(math.exp(mid)) <= FPR0:
                hi = mid
            else:
                lo = mid
        h = math.exp(hi)
        c["h"][kk] = h
        cnt, _, _ = cusum_run(xt, kv, (h * np.exp(lf))[:, None, None])
        c["cal_counts"][kk] = cnt.sum(axis=-1).T          # (n_cal, n_h)
    del xt
    say(f"#   calibration {trt}: every threshold from {nc} arrays")
    return c


# ----------------------------------------------------------------------------------------
# one configuration: context and the checks from its records
# ----------------------------------------------------------------------------------------
class Conf:
    def __init__(self, P, ei, trt):
        self.ei, self.trt = ei, trt
        self.name, self.branch, self.n_eval = P.ensembles[ei]
        self.tag = conf_tag(P, ei, trt)
        self.ck = (self.name, trt)
        self.n_cal = P.n_cal
        self.path = P.run / "records" / f"{self.tag}.npz"
        self.Z = np.load(self.path) if self.path.exists() else None
        self.keys = set(self.Z.files) if self.Z is not None else set()
        self.est, self.boot, self.jkc, self.jke = {}, {}, {}, {}
        self.mf, self.kst, self.thr, self.win = {}, {}, {}, {}
        self._sub = {}

    def sub(self, k, n):
        """The first n evaluation arrays of a record, decompressed once."""
        if k not in self._sub:
            self._sub[k] = self.Z[k][:n]
        return self._sub[k]


def q_of(h, wc, log_e):
    """Replicate and jackknife factors of a calibration histogram (n_cal, cells)."""
    hf = h.astype(np.float64)
    tot = hf.sum(axis=0)
    qs = np.array([quantile_from_hist(row, log_e, 1.0 - FPR0) for row in wc @ hf])
    qj = np.array([quantile_from_hist(tot - hf[j], log_e, 1.0 - FPR0) for j in range(hf.shape[0])])
    return qs, qj


def entries_of(rn, ro, T):
    """The calibration entry that sets the threshold of a threshold rule at every t."""
    if rn in CLASS_OF:
        return [CLASS_OF[rn]] * T
    if rn == "const_eol":
        return [("age", ro, T - 1)] * T
    if rn == "const_age":
        return [("age", ro, ti) for ti in range(T)]
    if rn == "const_age_prev":
        return [("age", ro, max(ti - 1, 0)) for ti in range(T)]
    if rn == "const_age_next":
        return [("age", ro, min(ti + 1, T - 1)) for ti in range(T)]
    raise KeyError(rn)


def thresholds_of(cx, P, rn, kind, ro, ti):
    c = cx.th
    if rn == "const_t0":
        return c["theta0"]
    if kind == "const":
        e = entries_of(rn, ro, P.T)[ti]
        return float(c["age"][ro][e[2]])
    if kind == "band":
        return c["theta0"] * cx.laws["rho"][ro][ti]
    if kind == "probe":
        return c["thp"] * cx.laws["rhop"][ro][ti]
    if kind == "ewma":
        return c["k"][rn]
    if kind == "cusum":
        return c["h"][CUSUM_K[rn]]
    raise KeyError(rn)


def check_conf_records(chk, P, cx, tabs, ties, own, say):
    Z = cx.Z
    e92, e9 = P.e92, P.e9
    B, N, K, T = P.B, P.N, P.K, P.T
    nE, nC = cx.n_eval, cx.n_cal
    edges = edges_of(e9)
    log_e = np.log(edges)
    mid = e9.hist_bins // 2
    lev = e9.ci_level
    lf_ref = np.linspace(np.log(e92.h_lo), np.log(e92.h_hi), int(e92.n_h))
    hm_ref = 2.0 ** (np.arange(e92.hm_exp[0], e92.hm_exp[1] + 1) / e92.hm_exp[2])
    chk.rel("records: t_rel equals the time grid", Z["t_rel"], np.array(P.t_grid), TOL_REC, cx.tag)
    chk.rel("records: log_edges equal E3.1's cells with E9's settings (log of edges_of)", Z["log_edges"], log_e,
            TOL_REC, cx.tag)
    chk.rel("records: h grid, 41 log-spaced factors on [0.8, 1.25]", Z["h_factors"], np.exp(lf_ref), TOL_REC, cx.tag)
    chk.rel("records: matched h grid, 2^(j/4), j = -8 ... 24", Z["h_matched_factors"], hm_ref, TOL_REC, cx.tag)
    chk.rel("records: sigma_p0 = the t0 law value of probe_direct (build_laws)", Z["sigma_p0"], cx.laws["sp0"],
            TOL_REC, cx.tag)
    chk.flag("laws: sigma_p0 equals the protocol's value (0.186 per time point, 0.241 per inference) to three decimals",
             abs(cx.laws["sp0"] - SIGMA_P0[cx.trt]) <= 5e-4, f"{cx.tag} {cx.laws['sp0']}")
    lf = np.log(Z["h_factors"])
    lhm = np.log(Z["h_matched_factors"])
    j_one = int(np.argmin(np.abs(lf)))
    m_one = int(np.argmin(np.abs(lhm)))
    chk.flag("records: the h grid and the matched grid hold the factor 1", abs(lf[j_one]) < 1e-12 and abs(lhm[m_one]) < 1e-12,
             cx.tag)
    # bootstrap weights
    g = np.random.default_rng(np.random.SeedSequence([e92.seed_base, e92.branch_bootstrap, cx.ei]))
    wc = np.stack([np.bincount(g.integers(0, nC, nC), minlength=nC) for _ in range(B)])
    we = np.stack([np.bincount(g.integers(0, nE, nE), minlength=nE) for _ in range(B)])
    chk.exact("records: bootstrap weights regenerated (SeedSequence([seed_base, 92, ensemble index]), blocks)",
              np.concatenate([wc, we], axis=1), np.concatenate([Z["w_cal"], Z["w_eval"]], axis=1).astype(np.int64),
              cx.tag)
    wc = wc.astype(np.float64)
    we = we.astype(np.float64)
    cx.we = we
    wsum = we.sum(axis=1)
    # replicate and jackknife factors of every calibration entry
    qf = {}
    for cl in CLASSES:
        qf[cl] = q_of(Z[f"class_{cl}__hcal"], wc, log_e)
    for ro in READOUTS:
        hA = Z[f"age_table__{ro}__hcal"]
        for ti in range(T):
            qf[("age", ro, ti)] = q_of(hA[:, ti], wc, log_e)
    cx.qf = qf
    CL = cx.cal
    for ro in READOUTS:
        chk.exact("calibration: age-table histograms of every calibration array and t (rebuilt)",
                  CL["age_hcal"][ro], Z[f"age_table__{ro}__hcal"].astype(np.int64), f"{cx.tag} {ro}")
        chk.rel("calibration: age table theta(t) per readout (rebuilt, numpy quantile)", CL["age"][ro],
                Z[f"age_table__{ro}__value"], TOL_K, f"{cx.tag} {ro}")
    chk.rel("calibration: theta0 equal for both readouts at t0 (s(t0) = 1 on the calibration arrays)",
            [CL["age"]["ratio"][0], CL["theta0"]], [CL["age"]["direct"][0], CL["age"]["direct"][0]], 0.0, cx.tag)
    chk.flag("calibration: s(t0) = 1 on every calibration array", bool(np.all(CL["s_t0"] == 1.0)), cx.tag)
    for cl in CLASSES:
        chk.exact("calibration: class histograms of every calibration array (rebuilt)", CL["hcal"][cl],
                  Z[f"class_{cl}__hcal"].astype(np.int64), f"{cx.tag} {cl}")
    vals = {"plain": CL["theta0"], "probe": CL["thp"], **CL["k"]}
    for cl in CLASSES:
        chk.rel("calibration: theta0, theta_p and the EWMA k (rebuilt; k at 1e-12 relative)", vals[cl],
                Z[f"class_{cl}__value"], TOL_K, f"{cx.tag} {cl}")
    for kk in ("k", "k1", "k01"):
        chk.rel("calibration: CUSUM h, bisection in log h on [h_min, h_max], 50 steps (k = 0.35, 1, 0.1)", CL["h"][kk],
                Z[f"h_star_{kk}"], TOL_H, f"{cx.tag} {kk}")
        br = CL["bracket"][kk]
        chk.flag("calibration: [h_min, h_max] brackets FPR0 (rate above at h_min, at most at h_max)",
                 br[0] > FPR0 >= br[1], f"{cx.tag} {kk} {br}")
        chk.exact("calibration: CUSUM calibration counts on the h grid (rebuilt)", CL["cal_counts"][kk],
                  Z[f"cusum_cal_counts_{kk}"].astype(np.int64), f"{cx.tag} {kk}")
    th = {"theta0": CL["theta0"], "age": CL["age"], "thp": CL["thp"], "k": dict(CL["k"]), "h": dict(CL["h"]),
          "sp0": cx.laws["sp0"]}
    cx.th = th
    # calibration.csv
    for c, ro, t in cal_classes(P):
        r = tabs.cal.get(cx.ck + (c, ro, tkey(t)))
        if r is None:
            continue
        kk = None
        if c in CLASSES:
            v, q = vals[c], qf[c][0]
        elif c == "age_table":
            ti = P.t_grid.index(t)
            v, q = float(th["age"][ro][ti]), qf[("age", ro, ti)][0]
        elif c.startswith("cusum_h"):
            kk = {K_LABEL[x]: x for x in K_LABEL}[c[len("cusum_h_k"):]]
            v, q = th["h"][kk], None
        else:
            v, q = th["sp0"], None
        tol = TOL_H if kk else TOL_K
        chk.rel("calibration.csv: values (theta0, theta_p, k, theta(t), h, sigma_p0)", v, fnum(r["value"]), tol,
                f"{cx.tag} {c} {ro} {t:g}")
        if kk:
            lo, hi = percentile_interval(Z[f"h_boot_{kk}"], lev)
        elif q is None:
            lo, hi = math.nan, math.nan
        else:
            pl, ph = percentile_interval(q, lev)
            lo, hi = v * pl, v * ph
        chk.rel("calibration.csv: percentile intervals (value times the replicate factors; h replicates; none for "
                "sigma_p0)", [lo, hi], [fnum(r["ci_lo"]), fnum(r["ci_hi"])], 1e-10, f"{cx.tag} {c} {ro} {t:g}")
    # every rule and readout
    tot_a = float(N * K)
    cells_ok = factors_ok = True
    for rn, kind in P.rules:
        for ro in READOUTS:
            pre = f"{rn}__{ro}__"
            cnt = Z[pre + "cnt"].astype(np.int64)
            anyc = Z[pre + "any"].astype(np.int64)
            exact = {"fpr": cnt.sum(axis=-1).astype(np.float64), "alarm": anyc.astype(np.float64)}
            den = {"fpr": tot_a, "alarm": float(N)}
            for met in ("fpr", "alarm"):
                cx.est[(rn, ro, met)] = exact[met].sum(axis=0) / (nE * den[met])
                cx.jke[(rn, ro, met)] = (exact[met].sum(axis=0) - exact[met]) / ((nE - 1) * den[met])
            thr_t = [thresholds_of(cx, P, rn, kind, ro, ti) for ti in range(T)]
            cx.thr[(rn, ro)] = thr_t
            if kind == "cusum":
                kk = CUSUM_K[rn]
                hs = float(Z[f"h_star_{kk}"])
                Cc = Z[f"cusum_cal_counts_{kk}"].astype(np.float64)
                cB = wc @ Cc
                fb = np.array([h_from_counts(cB[b], FPR0 * wc[b].sum() * tot_a, lf) for b in range(B)], dtype=float)
                totC = Cc.sum(axis=0)
                fj = np.array([h_from_counts(totC - Cc[j], FPR0 * (nC - 1) * tot_a, lf) for j in range(nC)],
                              dtype=float)
                chk.rel("records: replicate h from the calibration counts on the h grid (log-linear)", hs * fb,
                        Z[f"h_boot_{kk}"], TOL_REC, f"{cx.tag} {rn}")
                chk.rel("records: jackknife h from the calibration counts on the h grid", hs * fj, Z[f"h_jk_{kk}"],
                        TOL_REC, f"{cx.tag} {rn}")
                fa = np.concatenate([Z[f"h_boot_{kk}"], Z[f"h_jk_{kk}"]]) / hs
                ok = bool(np.all(np.isfinite(fa)) and fa.min() >= Z["h_factors"][0] and fa.max() <= Z["h_factors"][-1])
                factors_ok &= ok
                chk.flag("R2: every replicate and jackknife h inside the h grid", ok, f"{cx.tag} {rn}")
                hc = {"fpr": Z[pre + "hcnt"].astype(np.float64), "alarm": Z[pre + "hany"].astype(np.float64)}
                same = np.array_equal(np.stack([hc["fpr"][..., j_one], hc["alarm"][..., j_one]]),
                                      np.stack([exact["fpr"], exact["alarm"]]))
                cells_ok &= same
                chk.exact("R2: CUSUM grid at h reproduces the exact counts (exceedances and alarmed inferences)",
                          np.stack([hc["fpr"][..., j_one], hc["alarm"][..., j_one]]),
                          np.stack([exact["fpr"], exact["alarm"]]), f"{cx.tag} {rn} {ro}")
                for met in ("fpr", "alarm"):
                    ex = interp_grid(hc[met], lf, Z[f"h_boot_{kk}"] / hs)          # (nE, T, B)
                    b = np.einsum("bn,ntb->bt", we, ex) / (wsum[:, None] * den[met])
                    cx.boot[(rn, ro, met)] = b
                    exj = interp_grid(hc[met], lf, Z[f"h_jk_{kk}"] / hs)
                    jc = exj.sum(axis=0).T / (nE * den[met])
                    cx.jkc[(rn, ro, met)] = jc
                    chk.scaled("records: replicate rates of the CUSUM rules (evaluation counts interpolated in log h)",
                               b, Z[pre + f"{met}_boot"], TOL_REC, f"{cx.tag} {rn} {ro} {met}")
                    chk.scaled("records: calibration jackknife rates of the CUSUM rules", jc, Z[pre + f"{met}_jk_cal"],
                               TOL_REC, f"{cx.tag} {rn} {ro} {met}")
            else:
                ent = entries_of(rn, ro, T)
                used = sorted(set(ent), key=str)
                qa = np.concatenate([np.concatenate([qf[e][0], qf[e][1]]) for e in used] + [[1.0]])
                j_lo, j_hi = window_rule(qa, log_e, e9.window_lo, e9.window_hi)
                cx.win[(rn, ro)] = (j_lo, j_hi)
                hb = {"fpr": Z[pre + "hb"].astype(np.int64), "alarm": Z[pre + "mb"].astype(np.int64)}
                ha = {"fpr": Z[pre + "hb_above"].astype(np.int64), "alarm": Z[pre + "mb_above"].astype(np.int64)}
                chk.exact("records: width of the stored cells (E3.2's window rule over the entries used)",
                          np.array(hb["fpr"].shape[-1]), np.array(j_hi - j_lo + 2), f"{cx.tag} {rn} {ro}")
                ok = bool(edges[j_lo - 1] < qa.min() and qa.max() <= edges[j_hi + 1])
                factors_ok &= ok
                chk.flag("R2: every replicate and jackknife factor inside the stored cells", ok, f"{cx.tag} {rn} {ro}")
                k1 = mid + 1 - j_lo
                for met in ("fpr", "alarm"):
                    same = np.array_equal(ha[met] + hb[met][..., k1:].sum(axis=-1), exact[met].astype(np.int64))
                    cells_ok &= same
                    chk.exact("R2: stored cells exact at every rule's threshold", ha[met] + hb[met][..., k1:].sum(axis=-1),
                              exact[met].astype(np.int64), f"{cx.tag} {rn} {ro} {met}")
                    ctw = window_top(hb[met], ha[met])
                    b = np.empty((B, T))
                    jc = np.empty((nC, T))
                    for e in used:
                        tis = [ti for ti in range(T) if ent[ti] == e]
                        ex, ok1 = exceed_q(ctw[:, tis], hb[met][:, tis], log_e, j_lo, qf[e][0])
                        exj, ok2 = exceed_q(ctw[:, tis], hb[met][:, tis], log_e, j_lo, qf[e][1])
                        b[:, tis] = np.einsum("bn,ntb->bt", we, ex) / (wsum[:, None] * den[met])
                        jc[:, tis] = exj.sum(axis=0).T / (nE * den[met])
                    cx.boot[(rn, ro, met)] = b
                    cx.jkc[(rn, ro, met)] = jc
                    chk.scaled("records: replicate rates of the threshold rules from the stored cells", b,
                               Z[pre + f"{met}_boot"], TOL_REC, f"{cx.tag} {rn} {ro} {met}")
                    chk.scaled("records: calibration jackknife rates of the threshold rules", jc, Z[pre + f"{met}_jk_cal"],
                               TOL_REC, f"{cx.tag} {rn} {ro} {met}")
            # pooled records: cells, window counts, CUSUM matched grid
            pool = Z[pre + "pool"].astype(np.int64)
            if kind == "cusum":
                chk.exact("records: pooled cells empty for the CUSUM rules", pool, np.zeros_like(pool),
                          f"{cx.tag} {rn} {ro}")
                ph = Z[pre + "pool_h"].astype(np.float64)
                chk.exact("records: pooled CUSUM counts at h on the matched grid equal the exact counts",
                          ph[:, m_one], exact["fpr"].sum(axis=0), f"{cx.tag} {rn} {ro}")
            else:
                chk.exact("records: pooled cells hold every evaluation value", pool.sum(axis=-1),
                          np.full(T, nE * N * K), f"{cx.tag} {rn} {ro}")
                chk.exact("R2: pooled cells exact at the threshold", pool[:, mid + 1:].sum(axis=-1),
                          exact["fpr"].sum(axis=0).astype(np.int64), f"{cx.tag} {rn} {ro}")
            for n in e92.window_n:
                wh = Z[pre + f"whist{n}"].astype(np.int64)
                chk.exact("records: window-count histograms cover every window and every alarm",
                          np.stack([wh.sum(axis=-1), (wh * np.arange(wh.shape[-1])).sum(axis=-1)]),
                          np.stack([np.full(T, nE * K * (N // n)), exact["fpr"].sum(axis=0).astype(np.int64)]),
                          f"{cx.tag} {rn} {ro} n={n}")
            # matched factors and window rules, then fpr.csv
            s1, s2 = Z[pre + "s1"], Z[pre + "s2"]
            for ti in range(T):
                if kind == "cusum":
                    mf = h_from_counts(Z[pre + "pool_h"][ti], FPR0 * nE * N * K, lhm, loglog=True)
                else:
                    q = quantile_from_hist(pool[ti].astype(np.float64), log_e, 1.0 - FPR0)
                    mf = q if 0.25 < q < 4.0 else None
                cx.mf[(rn, ro, ti)] = mf
                for n in e92.window_n:
                    cx.kst[(rn, ro, ti, n)] = kstar_of(Z[pre + f"whist{n}"][ti], e92.window_alpha)
            for ti, t in enumerate(P.t_grid):
                r = tabs.fpr.get(cx.ck + (rn, ro, tkey(t)))
                if r is None:
                    continue
                where = f"{cx.tag} {rn} {ro} t={t:g}"
                ck_lab = {"k": e92.cusum_k, "k1": e92.cusum_k_large, "k01": e92.cusum_k_small}
                chk.flag("fpr.csv: labels (ensemble, read_noise, m, c, kind, n_cal, n_eval, interval, cusum_k)",
                         r["ensemble"] == cx.name and r["read_noise"] == cx.trt and int(r["m"]) == M_
                         and int(r["c"]) == C_ and r["kind"] == kind and int(r["n_cal"]) == nC
                         and int(r["n_eval"]) == nE and r["interval"] == "two_stage"
                         and (r["cusum_k"] == "" and r["scale_factor"] == "" if kind != "cusum" else
                              fnum(r["cusum_k"]) == ck_lab[CUSUM_K[rn]]), where)
                chk.rel("fpr.csv: threshold of every rule (theta, theta0 rho, theta_p rho_p, k, h)",
                        thr_t[ti], fnum(r["threshold"]), TOL_H if kind == "cusum" else TOL_K, where)
                if kind == "cusum":
                    sf = 1.0 if rn == "cusum_t0" else (cx.laws["rho"][ro][ti] if rn == "cusum_band"
                                                         else cx.laws["rhop"][ro][ti])
                    chk.rel("fpr.csv: CUSUM scale factor (1, rho, rho_p)", sf, fnum(r["scale_factor"]), TOL_REC, where)
                for met in ("fpr", "alarm"):
                    k_ = (rn, ro, met)
                    chk.rel("fpr.csv: point estimates (exact counts over the evaluation ensemble)", cx.est[k_][ti],
                            fnum(r[met]), TOL_REC, where)
                    jks = [cx.jkc[k_][:, ti], cx.jke[k_][:, ti]]
                    compare_bca(chk, "fpr.csv: BCa intervals (two-stage: both jackknives)",
                                cx.boot[k_][:, ti], cx.est[k_][ti], jks, lev, fnum(r[met + "_lo"]), fnum(r[met + "_hi"]),
                                None, ties, f"{where} {met}")
                    pl, ph_ = percentile_interval(cx.boot[k_][:, ti], lev)
                    chk.scaled("fpr.csv: percentile intervals", [pl, ph_], [fnum(r[met + "_pct_lo"]),
                                                                           fnum(r[met + "_pct_hi"])], 1e-10, where)
                sp = spreads(cnt[:, ti, :], s1[:, ti, :], s2[:, ti, :], anyc[:, ti], N)
                chk.scaled("fpr.csv: group and array spreads, frozen share (E3.1's spreads of the records)",
                           [sp[k_] for k_ in sp], [fnum(r[k_]) for k_ in sp], 1e-10, where, scale=1.0)
                mf = cx.mf[(rn, ro, ti)]
                if mf is None:
                    chk.flag("fpr.csv: matched factor (pooled cells or CUSUM matched grid; empty outside)",
                             r["matched_factor"] == "", where)
                else:
                    chk.rel("fpr.csv: matched factor (pooled cells or CUSUM matched grid; empty outside)", mf,
                            fnum(r["matched_factor"]), TOL_REC, where)
                for n in e92.window_n:
                    ks, gam, sh_ = cx.kst[(rn, ro, ti, n)]
                    chk.exact("fpr.csv: k*(n) from the stored window-count histograms", np.array(ks),
                              np.array(int(r[f"kstar_{n}"])), f"{where} n={n}")
                    chk.rel("fpr.csv: gamma(n) and share(>= k*) of the randomized count rule", [gam, sh_],
                            [fnum(r[f"gamma_{n}"]), fnum(r[f"window_share_at_kstar_{n}"])], TOL_REC, f"{where} n={n}")
    own["cells_ok"][cx.tag] = cells_ok
    own["factors_ok"][cx.tag] = factors_ok
    # contrasts.csv: every rule against the band of the same readout
    for rn, kind in P.rules:
        if rn == "band":
            continue
        for ro in READOUTS:
            for met in ("fpr", "alarm"):
                A, Bk = (rn, ro, met), ("band", ro, met)
                for ti, t in enumerate(P.t_grid):
                    r = tabs.con.get(cx.ck + (ro, rn, met, tkey(t)))
                    if r is None:
                        continue
                    where = f"{cx.tag} {rn} {ro} {met} t={t:g}"
                    d = float(cx.est[A][ti] - cx.est[Bk][ti])
                    bd = cx.boot[A][:, ti] - cx.boot[Bk][:, ti]
                    jks = [cx.jkc[A][:, ti] - cx.jkc[Bk][:, ti], cx.jke[A][:, ti] - cx.jke[Bk][:, ti]]
                    chk.flag("contrasts.csv: base and interval labels (band, two_stage)",
                             r["base"] == "band" and r["interval"] == "two_stage", where)
                    chk.scaled("contrasts.csv: a, b and the difference", [cx.est[A][ti], cx.est[Bk][ti], d],
                               [fnum(r["a"]), fnum(r["b"]), fnum(r["diff"])], TOL_REC, where, scale=1.0)
                    compare_bca(chk, "contrasts.csv: BCa intervals of the paired differences", bd, d, jks, lev,
                                fnum(r["diff_lo"]), fnum(r["diff_hi"]), fnum(r["p_bca"]), ties, where,
                                name_p="contrasts.csv: p values (E11's bca_p)")
    say(f"# {cx.tag}: records checked (weights, factors, cells, replicates, fpr.csv, contrasts.csv, calibration.csv)")


# ----------------------------------------------------------------------------------------
# evaluation arrays rebuilt from the seeds
# ----------------------------------------------------------------------------------------
def fault_positions(P, ei, n_eval):
    """Trial positions of every offset fault: SeedSequence([seed_base, 93, ensemble index])."""
    e92 = P.e92
    g = np.random.default_rng(np.random.SeedSequence([e92.seed_base, e92.branch_fault, ei]))
    n = int(e92.n_trials)
    out = {}
    for fname, kind, d in P.faults:
        if kind not in OFFSET_KINDS:
            continue
        aa = g.integers(0, n_eval, n)
        rr = g.integers(0, int(P.e9.R), n)
        cc = g.integers(0, P.K if kind == "checksum_offset" else int(P.e9.C), n)
        sg = np.where(g.integers(0, 2, n) == 0, 1.0, -1.0)
        out[fname] = (aa, rr, cc, sg)
    return out


def eval_ensemble(P, dev, lw, ei, n_sub):
    """The statistics of the first n_sub arrays of an evaluation ensemble at every t, both treatments."""
    e9, e11 = P.e9, P.e11
    name, branch, nE = P.ensembles[ei]
    bx = e11.branch_extra_eval + (branch - e9.branch_eval)
    N, K, T = P.N, P.K, P.T
    E = {"s": np.empty((n_sub, T)), "X": np.empty((n_sub, N, e9.R)), "branch_x": bx}
    for trt in READS:
        E[trt] = {"r": np.empty((n_sub, T, N, K)), "u": np.empty((n_sub, T, N, K)),
                  "fr": {f: np.empty((n_sub, T, N)) for f in E11_FAULTS},
                  "fu": {f: np.empty((n_sub, T, N)) for f in E11_FAULTS}}
    for i in range(n_sub):
        E["X"][i] = streams(e9, branch, M_, C_, i)[3].random((N, e9.R))      # E9's input stream (build)
        for ti, out, outf, sc in run_array(P, dev, lw, i, branch, bx):
            E["s"][i, ti] = sc
            for trt in READS:
                D = E[trt]
                D["r"][i, ti] = out[("band_direct", trt)][0]
                D["u"][i, ti] = out[("probe_direct", trt)][0]
                for f in E11_FAULTS:
                    D["fr"][f][i, ti] = outf[("band_direct", trt)][0][f]
                    D["fu"][f][i, ti] = outf[("probe_direct", trt)][0][f]
    E["xbar"] = E["X"].mean(axis=2)
    return E


def r1_check(E):
    """R1: r - u = x-bar times one value per group (x regenerated from E9's input stream); the largest
    relative deviation over arrays, t, groups and treatments."""
    worst = 0.0
    xb = E["xbar"]
    for trt in READS:
        d = E[trt]["r"] - E[trt]["u"]                               # (n, T, N, K)
        Pg = np.einsum("an,atnk->atk", xb, d) / (xb * xb).sum(axis=1)[:, None, None]
        fit = xb[:, None, :, None] * Pg[:, :, None, :]
        scale = np.maximum(np.abs(fit).max(axis=2), 1e-300)
        worst = max(worst, float((np.abs(d - fit).max(axis=2) / scale).max()))
    return worst


def healthy_rules(P, cx, D, ro, ti):
    """Alarms, signed statistics and cell statistics of every rule on the rebuilt arrays at (t, readout)."""
    e92 = P.e92
    lw = cx.laws
    sc = D["s"][:, ti][:, None, None] if ro == "ratio" else 1.0
    r, u = D["r"][:, ti], D["u"][:, ti]
    z = sc * r
    rho, rhop, sp0 = lw["rho"][ro][ti], lw["rhop"][ro][ti], lw["sp0"]
    out = {}
    for rn, kind in P.rules:
        thr = cx.thr[(rn, ro)][ti]
        o = {}
        if kind in ("const", "band"):
            st = np.abs(z)
            o.update(al=st > thr, sg=z / thr, cell=(st, thr))
        elif kind == "probe":
            zp = sc * u
            st = np.abs(zp)
            o.update(al=st > thr, sg=zp / thr, cell=(st, thr))
        elif kind == "ewma":
            sh = int(rn[6:])
            z2 = z * z
            if rn.startswith("ewma_g"):
                v = ewma_prev(np.transpose(z2, (0, 2, 1)), sh, int(e92.ewma_passes))     # (S, K, N)
                uu = z / np.sqrt(np.transpose(v, (0, 2, 1)))
            else:
                v = ewma_prev(z2.mean(axis=2), sh, int(e92.ewma_passes))                 # (S, N)
                uu = z / np.sqrt(v[:, :, None])
            st = np.abs(uu)
            o.update(al=st > thr, sg=uu / thr, cell=(st, thr), v=v)
        elif kind == "cusum":
            if rn in ("cusum_t0", "cusum_band"):
                x = (z - D["xbP0"]) / sp0
                if rn == "cusum_band":
                    x = x / rho
            else:
                x = (sc * u) / (sp0 * rhop)
            o.update(x=x, sg=x)
        out[rn] = o
    return out


def check_eval_t(chk, P, cx, D, ro, ti, n_sub, acc):
    """Statistics of every rule at (t, readout) against the records; returns the healthy streams."""
    Z = cx.Z
    e92, e9 = P.e92, P.e9
    edges = edges_of(e9)
    lf = np.log(Z["h_factors"])
    t = P.t_grid[ti]
    H = healthy_rules(P, cx, D, ro, ti)
    r2n = min(int(e92.r2_arrays), n_sub)
    for rn, kind in P.rules:
        pre = f"{rn}__{ro}__"
        where = f"{cx.tag} {rn} {ro} t={t:g}"
        o = H[rn]
        mf = cx.mf.get((rn, ro, ti))
        if kind == "cusum":
            kk = CUSUM_K[rn]
            h = cx.th["h"][kk]
            kv = {"k": e92.cusum_k, "k1": e92.cusum_k_large, "k01": e92.cusum_k_small}[kk]
            hb = Z[f"h_boot_{kk}"]
            hl = [h] + list(h * Z["h_factors"]) + list(h * Z["h_matched_factors"]) + [hb.min(), hb.max()]
            if mf is not None:
                hl.append(h * mf)
            xt = np.ascontiguousarray(np.transpose(o["x"], (1, 0, 2)))
            keep = (0, len(hl) - 1) if mf is not None else (0,)
            cnt, anyc, seqs = cusum_run(xt, float(kv), np.array(hl)[:, None, None], keep=keep)
            nh, nm_ = len(Z["h_factors"]), len(Z["h_matched_factors"])
            o["al"] = np.transpose(seqs[0], (1, 0, 2))
            if mf is not None:
                o["alm"] = np.transpose(seqs[len(hl) - 1], (1, 0, 2))
            chk.exact("evaluation: CUSUM counts on the h grid per array, group-summed (hcnt, hany)",
                      np.stack([cnt[1:1 + nh].sum(axis=-1).T, anyc[1:1 + nh].T]),
                      np.stack([cx.sub(pre + "hcnt", n_sub)[:, ti], cx.sub(pre + "hany", n_sub)[:, ti]]).astype(np.int64),
                      where)
            acc.setdefault((rn, ro, "pool_h"), np.zeros((P.T, nm_), np.int64))[ti] += \
                cnt[1 + nh:1 + nh + nm_].sum(axis=(1, 2))
            if r2n:
                i0 = 1 + nh + nm_
                direct = cnt[i0:i0 + 2, :r2n].sum(axis=(1, 2)).astype(float)
                ip = interp_grid(cx.sub(pre + "hcnt", n_sub)[:r2n, ti].astype(float), lf,
                                 np.array([hb.min(), hb.max()]) / h).sum(axis=0)
                acc["r2"] = max(acc.get("r2", 0.0), float(np.max(np.abs(ip - direct) / np.maximum(direct, 1.0))))
        al = o["al"]
        chk.exact("evaluation: exceedances per array, group and t of every rule and readout (cnt)", al.sum(axis=1),
                  cx.sub(pre + "cnt", n_sub)[:, ti], where)
        chk.exact("evaluation: alarmed inferences per array and t of every rule and readout (any)",
                  al.any(axis=2).sum(axis=1), cx.sub(pre + "any", n_sub)[:, ti], where)
        sgv = o["sg"]
        r1, r2 = cx.sub(pre + "s1", n_sub)[:, ti], cx.sub(pre + "s2", n_sub)[:, ti]
        chk.scaled("evaluation: sums of the signed statistic over its threshold, CUSUM input (s1)", sgv.sum(axis=1), r1,
                   TOL_SUM, where, scale=max(float(np.sqrt(np.abs(r2).max() * P.N)), 1e-300))
        chk.scaled("evaluation: sums of its square (s2)", (sgv * sgv).sum(axis=1), r2, TOL_SUM, where)
        if "cell" in o:
            st, thr = o["cell"]
            full = np.stack([hist_counts(st[a], thr * edges) for a in range(n_sub)])
            acc.setdefault((rn, ro, "pool"), np.zeros((P.T, full.shape[-1]), np.int64))[ti] += full.sum(axis=0)
            if (rn, ro) in cx.win:
                j_lo, j_hi = cx.win[(rn, ro)]
                fm = np.stack([hist_counts(st[a].max(axis=1), thr * edges) for a in range(n_sub)])
                chk.exact("evaluation: stored cells and the counts above them (hb, hb_above, mb, mb_above)",
                          np.concatenate([full[:, j_lo:j_hi + 2], full[:, j_hi + 2:].sum(axis=1)[:, None],
                                          fm[:, j_lo:j_hi + 2], fm[:, j_hi + 2:].sum(axis=1)[:, None]], axis=1),
                          np.concatenate([cx.sub(pre + "hb", n_sub)[:, ti], cx.sub(pre + "hb_above", n_sub)[:, ti][:, None],
                                          cx.sub(pre + "mb", n_sub)[:, ti], cx.sub(pre + "mb_above", n_sub)[:, ti][:, None]],
                                         axis=1).astype(np.int64), where)
            if mf is not None:
                o["alm"] = st > mf * thr
        for n in e92.window_n:
            acc.setdefault((rn, ro, f"whist{n}"), np.zeros((P.T, int(n) + 1), np.int64))[ti] += window_hist(al, int(n))
        o.pop("sg", None)
        o.pop("cell", None)
    return H


def compare_pooled(chk, P, cx, acc, n_sub):
    Z = cx.Z
    full = n_sub == cx.n_eval
    for key, v in acc.items():
        if key == "r2":
            continue
        rn, ro, what = key
        ref = Z[f"{rn}__{ro}__{what}"].astype(np.int64)
        if full:
            chk.exact("evaluation: pooled cells, matched-grid CUSUM counts and window-count histograms (every array)",
                      v, ref, f"{cx.tag} {rn} {ro} {what}")
        else:
            chk.flag("evaluation: pooled cells, matched-grid counts and window histograms bound the rebuilt arrays",
                     bool(np.all(v <= ref)), f"{cx.tag} {rn} {ro} {what}")


# ----------------------------------------------------------------------------------------
# fault trials rebuilt from the seeds
# ----------------------------------------------------------------------------------------
def check_faults_t(chk, P, cx, D, X, H, ro, ti, pos, n_sub, fstat):
    Z = cx.Z
    e92 = P.e92
    N = P.N
    t = P.t_grid[ti]
    lam = C_ / M_
    lw = cx.laws
    rho, rhop, sp0 = lw["rho"][ro][ti], lw["rhop"][ro][ti], lw["sp0"]
    sv = D["s"][:, ti] if ro == "ratio" else np.ones(n_sub)
    zall = (D["s"][:, ti][:, None, None] if ro == "ratio" else 1.0) * D["r"][:, ti]
    for fname, kind, d in P.faults:
        if kind == "e11":
            aa = np.arange(cx.n_eval)
            gg = np.zeros(cx.n_eval, np.int64)
        else:
            aa, rr, cc, sg = pos[fname]
            gg = cc if kind == "checksum_offset" else cc // M_
        sel = np.flatnonzero(aa < n_sub)
        if sel.size == 0:
            continue
        a = aa[sel]
        k = gg[sel]
        n = sel.size
        rh = D["r"][a, ti, :, k]                     # (n, N) healthy residual of the trial's group
        uh = D["u"][a, ti, :, k]
        if kind == "e11":
            rf = D["fr"][fname][a, ti]
            u_on = uh + (rf - rh)
            u_st = D["fu"][fname][a, ti]
        else:
            xi = X[a, :, rr[sel]]                      # (n, N) the input of the device's row
            e = sg[sel] * d
            if kind == "data_offset":
                dr, dP = -lam * xi * e[:, None], -lam * e
            else:
                dr, dP = xi * e[:, None], e
            rf = rh + dr
            u_on = uh + (rf - rh)
            u_st = u_on - D["xbar"][a] * dP[:, None]
        scs = sv[a][:, None]
        zf = scs * rf
        zh = zall[a, :, k]
        res = {}
        for rn, kind_r in P.rules:
            thr = cx.thr[(rn, ro)][ti]
            mf = cx.mf.get((rn, ro, ti))
            hh = H[rn]
            alh = hh["al"][a, :, k]
            alhm = hh["alm"][a, :, k] if "alm" in hh else None
            if kind_r in ("const", "band"):
                stf = np.abs(zf)
                res[(rn, "static")] = (stf > thr, (stf > mf * thr) if mf is not None else None, alh, alhm)
            elif kind_r == "probe":
                for state, uv in (("onset", u_on), ("steady", u_st)):
                    stf = np.abs(scs * uv)
                    res[(rn, state)] = (stf > thr, (stf > mf * thr) if mf is not None else None, alh, alhm)
            elif kind_r == "ewma":
                sh = int(rn[6:])
                if rn.startswith("ewma_g"):
                    xin = zf * zf
                    v0 = hh["v"][a, k, 0]
                else:
                    z2 = zall[a] ** 2
                    z2[np.arange(n), :, k] = zf * zf
                    xin = z2.mean(axis=2)
                    v0 = hh["v"][a, 0]
                for state, v in (("onset", ewma_from(xin, v0, sh)), ("steady", ewma_prev(xin, sh, int(e92.ewma_passes)))):
                    stf = np.abs(zf) / np.sqrt(v)
                    res[(rn, state)] = (stf > thr, (stf > mf * thr) if mf is not None else None, alh, alhm)
        # CUSUM rules, every state in one run: thresholds h and h times the matched factor
        runs = []
        for rn, kind_r in P.rules:
            if kind_r != "cusum":
                continue
            for state in STATES[rn]:
                if rn in ("cusum_t0", "cusum_band"):
                    x = (zf - D["xbP0"][a, :, k]) / sp0
                    if rn == "cusum_band":
                        x = x / rho
                else:
                    x = (scs * (u_on if state == "onset" else u_st)) / (sp0 * rhop)
                runs.append((rn, state, x))
        xs = np.ascontiguousarray(np.transpose(np.stack([x for _, _, x in runs]), (2, 0, 1)))     # (N, runs, n)
        kmap = {"k": e92.cusum_k, "k1": e92.cusum_k_large, "k01": e92.cusum_k_small}
        kv = np.array([kmap[CUSUM_K[rn]] for rn, _, _ in runs], dtype=float)[None, :, None]
        hv = np.array([[cx.th["h"][CUSUM_K[rn]] for rn, _, _ in runs],
                       [cx.th["h"][CUSUM_K[rn]] * cx.mf[(rn, ro, ti)] if cx.mf.get((rn, ro, ti)) is not None else np.inf
                        for rn, _, _ in runs]])[:, :, None]
        _, _, seqs = cusum_run(xs, kv, hv, keep=(0, 1))
        for ri, (rn, state, _) in enumerate(runs):
            hh = H[rn]
            mf = cx.mf.get((rn, ro, ti))
            res[(rn, state)] = (seqs[0][:, ri, :].T, seqs[1][:, ri, :].T if mf is not None else None,
                                hh["al"][a, :, k], hh["alm"][a, :, k] if "alm" in hh else None)
        # against the per-trial records
        for (rn, state), (alf, alfm, alh, alhm) in res.items():
            pre = f"det__{fname}__{ro}__{rn}__{state}__{t:g}__"
            where = f"{cx.tag} {fname} {ro} {rn} {state} t={t:g}"
            if pre + "pf" not in cx.keys:
                chk.flag("faults: per-trial records present for every fault, rule, state, readout and t", False, where)
                continue
            ks10, ks100 = cx.kst[(rn, ro, ti, 10)][:2], cx.kst[(rn, ro, ti, 100)][:2]
            mF = trial_metrics(alf, ks10, ks100, N)
            mH = trial_metrics(alh, ks10, ks100, N)
            chk.exact("faults: trial arrays and groups (positions regenerated, SeedSequence([seed_base, 93, ensemble "
                      "index]); E11's faults: every array, group 0)", np.stack([a, k]),
                      np.stack([Z[pre + "arr"][sel], Z[pre + "grp"][sel]]).astype(np.int64), where)
            chk.rel("faults: per-trial detection and fault-free rates (pf, ph)", np.stack([mF[0], mH[0]]),
                    np.stack([Z[pre + "pf"][sel], Z[pre + "ph"][sel]]), TOL_REC, where)
            chk.exact("faults: first alarms of the faulty and the fault-free stream (ff, fh)", np.stack([mF[1], mH[1]]),
                      np.stack([Z[pre + "ff"][sel], Z[pre + "fh"][sel]]).astype(np.int64), where)
            chk.rel("faults: randomized window power, n = 10, 100, faulty and fault-free (wf, wh)",
                    np.stack([mF[2], mH[2], mF[3], mH[3]]),
                    np.stack([Z[pre + "wf10"][sel], Z[pre + "wh10"][sel], Z[pre + "wf100"][sel], Z[pre + "wh100"][sel]]),
                    TOL_REC, where)
            has_m = pre + "pmf" in cx.keys
            chk.flag("faults: matched-rate records present exactly where a matched factor exists",
                     has_m == (alfm is not None), where)
            if has_m and alfm is not None:
                chk.rel("faults: matched-rate detection and fault-free rates (pmf, pmh)",
                        np.stack([alfm.mean(axis=-1), alhm.mean(axis=-1)]),
                        np.stack([Z[pre + "pmf"][sel], Z[pre + "pmh"][sel]]), TOL_REC, where)
            fstat["rows"] += 1
        fstat["trials"] += n


# ----------------------------------------------------------------------------------------
# detection records: detection.csv and det_contrasts.csv
# ----------------------------------------------------------------------------------------
def check_detection_records(chk, P, cx, tabs, ties, pos, say):
    Z = cx.Z
    e92 = P.e92
    lev = P.e9.ci_level
    we = cx.we
    out = {}
    for fname, kind, d in P.faults:
        if kind == "e11":
            arr_ref, grp_ref = np.arange(cx.n_eval), np.zeros(cx.n_eval, np.int64)
        else:
            aa, rr, cc, sg = pos[fname]
            arr_ref, grp_ref = aa, (cc if kind == "checksum_offset" else cc // M_)
        n_tr = int(e92.n_trials) if kind != "e11" else cx.n_eval
        for ro in READOUTS:
            for ti in P.fault_ti:
                t = P.t_grid[ti]
                keys, cols = [], []
                for rn, kind_r in P.rules:
                    for state in STATES[rn]:
                        pre = f"det__{fname}__{ro}__{rn}__{state}__{t:g}__"
                        where = f"{cx.tag} {fname} {ro} {rn} {state} t={t:g}"
                        r = tabs.det.get(cx.ck + (fname, ro, rn, state, tkey(t)))
                        chk.flag("detection: per-trial records and a detection.csv row for every fault, rule, "
                                 "state, readout and t", pre + "pf" in cx.keys and r is not None, where)
                        if pre + "pf" not in cx.keys:
                            continue
                        chk.exact("detection: trial arrays and groups of every rule equal the regenerated positions",
                                  np.stack([Z[pre + "arr"], Z[pre + "grp"]]).astype(np.int64),
                                  np.stack([arr_ref, grp_ref]).astype(np.int64), where)
                        pf, ph = Z[pre + "pf"], Z[pre + "ph"]
                        ff, fh = Z[pre + "ff"], Z[pre + "fh"]
                        val = {"n_trials": float(len(pf)), "detection": pf.mean(), "fpr_pair": ph.mean(),
                               "excess": pf.mean() - ph.mean()}
                        lat = state in ("static", "onset")
                        for n in e92.latency_n:
                            val[f"first_within_{n}"] = float(np.mean(ff < n)) if lat else math.nan
                            val[f"first_within_{n}_fault_free"] = float(np.mean(fh < n)) if lat else math.nan
                        for n in e92.window_n:
                            ks, gam = cx.kst[(rn, ro, ti, n)][:2]
                            val.update({f"window_power_{n}": Z[pre + f"wf{n}"].mean(),
                                        f"window_fpr_pair_{n}": Z[pre + f"wh{n}"].mean(),
                                        f"kstar_{n}": float(ks), f"gamma_{n}": gam})
                        has_m = pre + "pmf" in cx.keys
                        val["detection_matched"] = Z[pre + "pmf"].mean() if has_m else math.nan
                        val["fpr_pair_matched"] = Z[pre + "pmh"].mean() if has_m else math.nan
                        if r is not None:
                            chk.flag("detection.csv: trial count and interval label (eval_only_thresholds_fixed)",
                                     len(pf) == n_tr and int(r["n_trials"]) == n_tr
                                     and r["interval"] == "eval_only_thresholds_fixed", where)
                            chk.scaled("detection.csv: every column from the per-trial records (rates, latencies, "
                                       "randomized window power, k*, gamma, matched)",
                                       [val[k_] for k_ in val], [fnum(r.get(k_)) for k_ in val], TOL_REC, where,
                                       scale=1.0)
                        keys.append((rn, state))
                        cols.append(np.stack([pf, pf - ph, Z[pre + "wf10"], Z[pre + "wf100"]], axis=1))
                if not keys or ("band", "static") not in keys:
                    continue
                X = np.concatenate(cols, axis=1)
                ib = keys.index(("band", "static"))
                # the excess minus the band's in alarm counts (integers), scaled back by 1/N
                cnt_x = [np.rint(X[:, 4 * i] * P.N) - np.rint((X[:, 4 * i] - X[:, 4 * i + 1]) * P.N)
                         for i in range(len(keys))]
                emb = np.stack([cnt_x[i] - cnt_x[ib] for i in range(len(keys))], axis=1)
                XA = np.concatenate([X, emb], axis=1)
                est, R, J = replicate_means(XA, arr_ref, cx.n_eval, we, drop_empty=True)
                nq = 4 * len(keys)
                est, R, J = est.copy(), R.copy(), J.copy()
                est[nq:] /= P.N
                R[:, nq:] /= P.N
                J[:, nq:] /= P.N
                lo_hi = np.percentile(R[:, :nq], [100 * (1 - lev) / 2, 100 * (1 + lev) / 2], axis=0)
                for i, (rn, state) in enumerate(keys):
                    r = tabs.dco.get(cx.ck + (fname, ro, rn, state, tkey(t)))
                    where = f"{cx.tag} {fname} {ro} {rn} {state} t={t:g}"
                    if r is None:
                        continue
                    mine, ref = [], []
                    for qi, qn in enumerate(("detection", "excess", "window_power_10", "window_power_100")):
                        c = 4 * i + qi
                        mine += [est[c], lo_hi[0, c], lo_hi[1, c]]
                        ref += [fnum(r[qn]), fnum(r[qn + "_lo"]), fnum(r[qn + "_hi"])]
                    chk.flag("det_contrasts.csv: interval label", r["interval"] == "eval_only_thresholds_fixed", where)
                    chk.scaled("det_contrasts.csv: values and stage-2 percentile intervals (detection, excess, "
                               "randomized window power)", mine, ref, 1e-10, where, scale=1.0)
                    c = nq + i
                    if rn == "band":
                        chk.flag("det_contrasts.csv: the band's own row has no contrast",
                                 all(r[k_] == "" for k_ in ("excess_minus_band", "excess_minus_band_lo",
                                                            "excess_minus_band_hi", "p_bca")), where)
                        continue
                    chk.scaled("det_contrasts.csv: paired excess minus the band's (integer counts / N, same trials)",
                               est[c], fnum(r["excess_minus_band"]), TOL_REC, where, scale=1.0)
                    compare_bca(chk, "det_contrasts.csv: BCa intervals of the excess minus the band's (jackknife over "
                                "the arrays holding trials)", R[:, c], est[c], [J[:, c]], lev,
                                fnum(r["excess_minus_band_lo"]), fnum(r["excess_minus_band_hi"]), fnum(r["p_bca"]),
                                ties, where, name_p="det_contrasts.csv: p values of the excess minus the band's")
                if fname == P1_FAULT and ti == 0:
                    out[(fname, ro, ti)] = (keys, X, arr_ref)
    say(f"# {cx.tag}: detection records checked")
    return out


# ----------------------------------------------------------------------------------------
# primary claims
# ----------------------------------------------------------------------------------------
def check_primary(chk, P, tabs, prim, ties):
    rows = tabs.raw["primary"]
    chk.flag("primary.csv: all ten claims present with finite values",
             len(rows) == len(PRIMARY) and all(np.isfinite([fnum(r[k_]) for k_ in ("diff", "diff_lo", "diff_hi", "p_bca",
                                                                                   "p_holm")]).all() for r in rows))
    if len(rows) != len(PRIMARY) or any(trt not in prim for trt in READS):
        chk.flag("primary.csv: the ten claims recomputed", False, "primary configurations or rows missing")
        return {}
    lev = P.e9.ci_level
    t0, t_last = P.t_grid[0], P.t_grid[-1]
    ens = P.ensembles[P.primary][0]
    mine = {}
    for trt in READS:
        cx, det = prim[trt]["cx"], prim[trt]["det"]
        if (P1_FAULT, "ratio", 0) not in det or (P1_FAULT, "direct", 0) not in det:
            chk.flag("primary.csv: the ten claims recomputed", False, f"{trt}: records of {P1_FAULT} at t0 missing")
            return {}
        # P1: randomized window power at n = 10, cusum_probe (onset) minus probe (onset), checksum_offset_0.3 at t0
        xs = {}
        for ro in READOUTS:
            keys, X, arr = det[(P1_FAULT, ro, 0)]
            i1, i2 = keys.index(("cusum_probe", "onset")), keys.index(("probe", "onset"))
            xs[ro] = (X[:, 4 * i1 + 2] - X[:, 4 * i2 + 2], arr)
        chk.flag("primary: P1 per trial equal for both readouts at t0", np.array_equal(xs["ratio"][0], xs["direct"][0]),
                 trt)
        x, arr = xs["direct"]
        e, Rr, Jh = replicate_means(x[:, None], arr, cx.n_eval, cx.we, drop_empty=True)
        Ja = replicate_means(x[:, None], arr, cx.n_eval, cx.we)[2]
        mine[trt, "P1", "both"] = (e[0], Rr[:, 0], [Jh[:, 0]], [Ja[:, 0]], "eval_only_thresholds_fixed",
                                   "cusum_probe (onset) minus probe (onset)", f"window power at n = 10, {P1_FAULT}", t0)
        for ro in READOUTS:
            for claim, rn in PRIMARY_RULE.items():
                A, Bk = (rn, ro, "fpr"), ("band", ro, "fpr")
                d = float(cx.est[A][-1] - cx.est[Bk][-1])
                bd = cx.boot[A][:, -1] - cx.boot[Bk][:, -1]
                jks = [cx.jkc[A][:, -1] - cx.jkc[Bk][:, -1], cx.jke[A][:, -1] - cx.jke[Bk][:, -1]]
                mine[trt, claim, ro] = (d, bd, jks, None, "two_stage", f"{rn} minus band", "false-alarm rate", t_last)
                cr = tabs.con.get((ens, trt, ro, rn, "fpr", tkey(t_last)))
                r = rows[PRIMARY.index((trt, claim, ro))]
                chk.flag("primary.csv: P2 and P4 equal their contrasts.csv rows (difference, interval, p, label)",
                         cr is not None and all(cr[a] == r[b] for a, b in (("diff", "diff"), ("diff_lo", "diff_lo"),
                                                                         ("diff_hi", "diff_hi"), ("p_bca", "p_bca"),
                                                                         ("interval", "interval"))), f"{trt} {claim} {ro}")
    ps = []
    for r, key in zip(rows, PRIMARY):
        trt, claim, ro = key
        where = f"{trt} {claim} {ro}"
        e, b, jks, jalt, lab, rule, qty, t = mine[key]
        chk.flag("primary.csv: labels (claim, read noise, readout, rule, quantity, t, interval)",
                 r["claim"] == claim and r["read_noise"] == trt and r["rule"] == rule and r["quantity"] == qty
                 and float(r["t_rel"]) == t and r["interval"] == lab
                 and (r["readout"] == "both (equal at t0)" if claim == "P1" else r["readout"] == ro), where)
        chk.scaled("primary.csv: differences (P1 from the per-trial records, P2 and P4 from the rates)", e,
                   fnum(r["diff"]), TOL_REC, where, scale=1.0)
        args_ = (fnum(r["diff_lo"]), fnum(r["diff_hi"]), fnum(r["p_bca"]))
        if jalt is not None:
            ok1 = bca_ok(b, e, jks, lev, *args_)
            if not (ok1[0] and ok1[1]) and bca_ok(b, e, jalt, lev, *args_)[:2] == (True, True):
                jks = jalt
                ties.p1_all_arrays += 1
        compare_bca(chk, "primary.csv: BCa intervals of the ten claims", b, e, jks, lev, *args_, ties, where,
                    name_p="primary.csv: p values (bca_p)")
        ps.append(fnum(r["p_bca"]))
    chk.rel("primary.csv: Holm over the ten claims (of the reproduced p values)", holm(ps),
            [fnum(r["p_holm"]) for r in rows], TOL_REC)
    for trt in READS:
        v = prim[trt].get("pdet", {}).get("P1")
        r = rows[PRIMARY.index((trt, "P1", "both"))]
        chk.flag("primary: P1 of the partial file equals primary.csv (difference, interval, p)",
                 v is not None and [repr(float(x)) for x in v] == [repr(fnum(r[k_])) for k_ in
                                                                   ("diff", "diff_lo", "diff_hi", "p_bca")], trt)
    return {key: (fnum(r["diff"]), fnum(r["diff_lo"]), fnum(r["diff_hi"]), fnum(r["p_bca"]), fnum(r["p_holm"]))
            for r, key in zip(rows, PRIMARY)}


# ----------------------------------------------------------------------------------------
# run log
# ----------------------------------------------------------------------------------------
def find_log(run, stamp):
    out_root = run.resolve().parent
    root = out_root.parent.parent if out_root.parent.name.lower() == "results" else out_root.parent
    return root / "logs" / "E9.2" / f"E9.2_{stamp}.log"


def _dec_tol(s):
    s = s.strip()
    m = re.match(r"^[+-]?\d*\.?(\d*)(e[+-]?\d+)?$", s)
    if not m:
        return -1.0
    tol = 0.5 * 10.0 ** (-len(m.group(1)))
    if m.group(2):
        tol *= 10.0 ** int(m.group(2)[1:])
    return tol * 1.0001 + 1e-15


def num_close(s, v):
    try:
        return abs(float(s) - v) <= _dec_tol(s)
    except (TypeError, ValueError):
        return False


def check_log(chk, P, tabs, log_path, prim_vals, own):
    if not log_path.exists():
        chk.flag("log: the run log is present", False, relpath(log_path))
        return
    chk.note("(note) run log", relpath(log_path))
    lines = [ln.split(" INFO ", 1)[1] if " INFO " in ln else ln
             for ln in log_path.read_text(encoding="utf-8").splitlines()]
    t_last = tkey(P.t_grid[-1])
    cks = [(P.ensembles[e][0], trt) for e, trt in P.confs]
    lab = lambda c: f"{c[0]}/{c[1]}"  # noqa: E731
    # budget lines
    seen = set()
    rx = re.compile(r"^budget criterion, (\S+) / (\S+) \(largest upper bound over t <= ([\d.]+)\): (.*?); "
                    r"rate at the last time point (.*)$")
    for ln in lines:
        m = rx.match(ln)
        if not m:
            continue
        rn, ro, bud, lst, rates = m.groups()
        seen.add((rn, ro))
        ok = [lab(c) for c in cks
              if max(fnum(tabs.fpr[c + (rn, ro, tkey(t))]["fpr_hi"]) for t in P.t_grid) <= P.e9.fpr_budget_ucb]
        chk.flag("log: budget criterion lines (configurations within budget)",
                 float(bud) == P.e9.fpr_budget_ucb and ((lst == "none" and not ok) or lst == ", ".join(ok)),
                 f"{rn} {ro}: {lst} vs {ok}")
        got = dict(x.split(": ") for x in rates.split(", "))
        good = set(got) == {lab(c) for c in cks} and all(
            num_close(got[lab(c)], fnum(tabs.fpr[c + (rn, ro, t_last)]["fpr"])) for c in cks)
        chk.flag("log: budget lines, rate at the last time point (four decimals)", good, f"{rn} {ro}")
    chk.flag("log: a budget line for every rule and readout", seen == {(r[0], ro) for r in P.rules for ro in READOUTS})
    # primary lines
    rx = re.compile(r"^primary claim (P\d), (\S+), (.+?), (.+?), t/t0 (\S+): (.+) ([+-]\d+\.\d+) \[([+-]\d+\.\d+), "
                    r"([+-]\d+\.\d+)\], p (\d+\.\d+), Holm (\d+\.\d+) \((\S+)\)$")
    n_p = 0
    for ln in lines:
        m = rx.match(ln)
        if not m:
            continue
        claim, trt, ro = m.group(1), m.group(2), m.group(3).split(" ")[0]
        v = prim_vals.get((trt, claim, ro))
        n_p += 1
        ok = v is not None and all(num_close(s, x) for s, x in zip(m.groups()[6:11], v))
        chk.flag("log: primary claim lines (difference, interval, p, Holm)", ok, f"{trt} {claim} {ro}")
    chk.flag("log: ten primary claim lines", n_p == len(PRIMARY))
    pl = [ln for ln in lines if ln.startswith("primary claims: ")]
    chk.flag("log: 'primary claims: 10 of 10 present with finite values: PASS'",
             len(pl) == 1 and pl[0].startswith("primary claims: 10 of 10 present") and pl[0].endswith("PASS"),
             pl[0] if pl else "missing")
    # calibration lines
    rx = re.compile(r"^config (\S+): sigma_p0 (\S+), theta0 (\S+), theta_probe (\S+), ewma k \{(.*)\}, h \{(.*)\}, "
                    r"theta\(t\) ratio \[(.*)\], direct \[(.*)\]$")
    n_c = 0
    for ln in lines:
        m = rx.match(ln)
        if not m or m.group(1) not in own["th"]:
            continue
        n_c += 1
        th = own["th"][m.group(1)]
        ok = num_close(m.group(2), th["sp0"]) and num_close(m.group(3), th["theta0"]) and num_close(m.group(4), th["thp"])
        ek = dict((a.strip().strip("'"), b) for a, b in (x.split(":") for x in m.group(5).split(",")))
        ok &= set(ek) == set(th["k"]) and all(num_close(ek.get(k_), th["k"][k_]) for k_ in th["k"])
        hk = dict((a.strip().strip("'"), b) for a, b in (x.split(":") for x in m.group(6).split(",")))
        ok &= all(num_close(hk.get(f"k={K_LABEL[kk]}"), th["h"][kk]) for kk in ("k", "k1", "k01"))
        for ro, gi in (("ratio", 7), ("direct", 8)):
            vals = m.group(gi).split(",")
            ok &= len(vals) == P.T and all(num_close(s, x) for s, x in zip(vals, th["age"][ro]))
        chk.flag("log: calibration line of every configuration (sigma_p0, theta0, theta_p, k, h, theta(t))", ok,
                 m.group(1))
    chk.flag("log: a calibration line for every configuration", n_c == len(own["th"]) and n_c == len(P.confs))
    # per-configuration summary lines
    rx = re.compile(r"^config (\S+): largest upper bound of the false-alarm rate: (.*); cells exact (\w+), factors inside "
                    r"the stored cells (\w+); identities at t0 (\w+); inputs regenerated equal (\w+); CUSUM grid against "
                    r"direct runs: largest relative difference ([\d.]+); [\d.]+ s$")
    n_s = 0
    for ln in lines:
        m = rx.match(ln)
        if not m:
            continue
        tag = m.group(1)
        ck = next((c for c in cks if f"{c[0]}__{c[1]}" == tag), None)
        if ck is None:
            continue
        n_s += 1
        got = dict(x.rsplit(" ", 1) for x in m.group(2).split(", "))
        exp = {f"{rn}/{ro}": max(fnum(tabs.fpr[ck + (rn, ro, tkey(t))]["fpr_hi"]) for t in P.t_grid)
               for rn, _ in P.rules for ro in READOUTS}
        chk.flag("log: per-configuration lines, largest upper bound of every rule and readout (four decimals)",
                 set(got) == set(exp) and all(num_close(got[k_], exp[k_]) for k_ in exp), tag)
        flags = {"cells": own["cells_ok"].get(tag), "factors": own["factors_ok"].get(tag), "id": own["id_by"].get(tag),
                 "r1": own["r1_ok"].get(tag)}
        chk.flag("log: per-configuration lines, cells exact, factors inside, identities, inputs as found here",
                 [m.group(i) for i in (3, 4, 5, 6)] == [str(flags[k_]) for k_ in ("cells", "factors", "id", "r1")],
                 f"{tag}: {[m.group(i) for i in (3, 4, 5, 6)]} vs {flags}")
        v = own["r2_by"].get(tag)
        if v is not None:
            chk.flag("log: R2 direct CUSUM runs, largest relative difference per configuration (rebuilt arrays)",
                     num_close(m.group(7), v), f"{tag}: {m.group(7)} vs {v:.6f}")
    chk.flag("log: a per-configuration line for every configuration", n_s == len(P.confs))
    wl = [ln for ln in lines if ln.startswith("written: ")]
    exp_n = {"fpr.csv": len(tabs.raw["fpr"]), "contrasts.csv": len(tabs.raw["contrasts"]),
             "detection.csv": len(tabs.raw["detection"]), "det_contrasts.csv": len(tabs.raw["det_contrasts"]),
             "calibration.csv": len(tabs.raw["calibration"]), "primary.csv": len(tabs.raw["primary"])}
    ok_w = len(wl) == 1
    if ok_w:
        got = dict(re.findall(r"(\w+\.csv) \((\d+)(?: rows)?\)", wl[0]))
        ok_w = {k_: int(v_) for k_, v_ in got.items()} == exp_n
    chk.flag("log: 'written:' line with the row count of every CSV", ok_w, wl[0] if wl else "missing")
    st = {k_: None for k_ in ("R2", "R1", "R0id", "R0", "R4")}
    for ln in lines:
        for k_, pre in (("R2", "R2 "), ("R1", "R1 "), ("R0id", "R0 identities"), ("R0", "R0 reproduction"),
                        ("R4", "R4 ")):
            if ln.startswith(pre):
                st[k_] = ln
    chk.flag("log: R2 statement agrees with this check (cells, factors, h grid, direct runs)",
             st["R2"] is not None and st["R2"].endswith("PASS") == own["r2_ok"], str(st["R2"]))
    if st["R2"] is not None and own["r2_max"] is not None:
        m = re.search(r"\(largest ([\d.]+)\)", st["R2"])
        chk.flag("log: R2 statement, largest relative difference of the direct runs over the configurations",
                 m is not None and num_close(m.group(1), own["r2_max"]), str(st["R2"]))
    chk.flag("log: R1 statement agrees with this check (inputs regenerated, x-bar P)",
             st["R1"] is not None and st["R1"].endswith("PASS") == own["r1_all"], str(st["R1"]))
    chk.flag("log: R0 identities statement agrees with the records",
             st["R0id"] is not None and st["R0id"].endswith("PASS") == own["id_ok"], str(st["R0id"]))
    if P.smoke:
        chk.flag("log: R0 reproduction stated as not applicable to a smoke run",
                 st["R0"] is not None and "not applicable" in st["R0"], str(st["R0"]))
    else:
        chk.flag("log: R0 reproduction statement agrees with this check",
                 st["R0"] is not None and st["R0"].rstrip().endswith("PASS") == own["r0_ok"], str(st["R0"]))
    chk.flag("log: R4 statement PASS", st["R4"] is not None and st["R4"].endswith("PASS"), str(st["R4"]))


def check_partial_ok(chk, P, own):
    """The 'ok' entries of every partial file against this check's own findings."""
    for e, trt in P.confs:
        tag = conf_tag(P, e, trt)
        p = P.run / "partial" / f"{tag}.json"
        if not p.exists():
            continue
        ok = json.loads(p.read_text(encoding="utf-8")).get("ok", {})
        mine = {"exact": own["cells_ok"].get(tag), "window": own["factors_ok"].get(tag), "identities": own["id_by"].get(tag),
                "inputs": own["r1_ok"].get(tag)}
        chk.flag("files: partial 'ok' (cells exact, factors inside, identities, inputs) as found here",
                 all(ok.get(k_) == v_ for k_, v_ in mine.items()), f"{tag}: {ok} vs {mine}")
        v = own["r2_by"].get(tag)
        if v is not None:
            chk.rel("files: partial 'ok', largest relative difference of the R2 direct runs", v,
                    float(ok.get("cusum_grid_max", math.nan)), 1e-12, tag)
            chk.flag("files: partial 'ok', R2 direct runs within r2_tol", ok.get("cusum_grid") == (v <= P.e92.r2_tol), tag)


# ----------------------------------------------------------------------------------------
# R0
# ----------------------------------------------------------------------------------------
def check_identities(chk, cx):
    Z = cx.Z
    ok = True
    for ro in READOUTS:
        for grp in (("const_t0", "const_age", "band"), ("cusum_t0", "cusum_band", "cusum_probe")):
            for what in ("cnt", "any"):
                ref = Z[f"{grp[0]}__{ro}__{what}"][:, 0]
                for rn in grp[1:]:
                    same = bool(np.array_equal(Z[f"{rn}__{ro}__{what}"][:, 0], ref))
                    ok &= same
                    chk.flag("R0: identities at t0 (const_t0 = const_age = band, the CUSUM rules with k = 0.35)",
                             same, f"{cx.tag} {ro} {rn} {what}")
    for rn in T0_THRESHOLD_RULES:
        for what in ("cnt", "any"):
            same = bool(np.array_equal(Z[f"{rn}__ratio__{what}"][:, 0], Z[f"{rn}__direct__{what}"][:, 0]))
            ok &= same
            chk.flag("R0: both readouts equal at t0 for every rule with a t0 threshold (all but const_eol, "
                     "const_age_next)", same, f"{cx.tag} {rn} {what}")
    same = bool(np.all(Z["scales"][:, 0] == 1.0))
    ok &= same
    chk.flag("R0: s(t0) = 1 on every evaluation array (records)", same, cx.tag)
    return ok


def r0_compare(chk, P, recs):
    """recs: {treatment: (record arrays of the hermes1 configuration, thresholds, faults)}. Band and probe of
    both readouts against E11's pinned records of hermes1 (its evaluation arrays 0 ... of branch 41)."""
    f = REPO / R0_E11.format(run=P.e92.r0_e11_run)
    if not f.exists():
        chk.flag("R0: E11's pinned records present", False, relpath(f))
        return False
    ok, n = True, 0
    with np.load(f) as R:
        same_t = np.array_equal(R["t_rel"], np.array(P.t_grid))
        chk.flag("R0: E11's time grid equals the run's", same_t)
        ok &= same_t
        for trt, (Zd, thr, th) in recs.items():
            ne = Zd["band__ratio__cnt"].shape[0]
            same = Zd["scales"].shape == R["scales"][:ne, :, 0].shape and np.array_equal(Zd["scales"], R["scales"][:ne, :, 0])
            ok &= same
            n += 1
            chk.flag("R0: the ratio scale of the evaluation arrays equals E11's (one reference cell)", same, trt)
            for rn in ("band", "probe"):
                for ro in READOUTS:
                    tag = f"{trt}__{rn}_{ro}"
                    for what in ("cnt", "any"):
                        b = R[f"{tag}__{what}"][:ne]
                        same = Zd[f"{rn}__{ro}__{what}"].shape == b.shape and bool(np.array_equal(Zd[f"{rn}__{ro}__{what}"], b))
                        ok &= same
                        n += 1
                        chk.flag("R0: band and probe of both readouts equal E11 (counts per array, group and t, alarmed "
                                 "inferences)", same, f"{tag} {what}")
                    th11 = float(R[f"{tag}__theta"])
                    same = th11 == (th["theta0"] if rn == "band" else th["thp"]) and np.array_equal(
                        th11 * np.asarray(R[f"{tag}__base_factor"]), np.asarray(thr[(rn, ro)]))
                    ok &= same
                    n += 1
                    chk.flag("R0: thresholds equal E11's (theta, theta times the law)", same, tag)
                    state = "static" if rn == "band" else "steady"
                    for fl in E11_FAULTS:
                        for ti in P.fault_ti:
                            t = P.t_grid[ti]
                            pf = Zd.get(f"det__{fl}__{ro}__{rn}__{state}__{t:g}__pf")
                            b = R[f"{tag}__det_{fl}"][:ne, ti]
                            same = pf is not None and pf.shape == b.shape and bool(np.array_equal(pf, b))
                            ok &= same
                            n += 1
                            chk.flag("R0: detection rates of E11's four faults equal E11's (band static, probe steady)",
                                     same, f"{tag} {fl} t={t:g}")
    chk.note("(note) R0 against E11's records", f"{n} comparisons, E11 run {P.e92.r0_e11_run}")
    return ok and n > 0


# ----------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="results/E9.2/<runstamp>")
    ap.add_argument("--n-eval", type=int, default=None,
                    help="evaluation arrays rebuilt per ensemble (default: every array of a smoke run, else 20)")
    ap.add_argument("--log", default=None, help="run log (default logs/E9.2/E9.2_<runstamp>.log)")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    out_lines = []
    t_start = time.perf_counter()

    def say(s, keep=False):
        print(s, flush=True)
        if keep:
            out_lines.append(s)

    say(f"# E9.2 independent check of {relpath(run)}", keep=True)
    chk = Checker()
    ties = TieStats()
    P = Plan(run)
    check_plan(chk, P)
    check_hashes(chk, P)
    tabs = Tabs(run)
    check_files_and_rows(chk, P, tabs)
    dev = MODELS[MODEL]
    say("# laws")
    lw, laws = laws_of(P)
    for trt in READS:
        for ro in READOUTS:
            chk.flag("laws: rho and rho_p equal 1 at t0", laws[trt]["rho"][ro][0] == 1.0 and laws[trt]["rhop"][ro][0] == 1.0,
                     f"{trt} {ro}")
    cal = {}
    for trt in READS:
        say(f"# calibration {trt}")
        cal[trt] = calibrate(chk, P, dev, lw, laws[trt], trt, say)
    own = {"r2_ok": True, "id_ok": True, "r0_ok": False, "r2_by": {}, "r2_max": None, "cells_ok": {}, "factors_ok": {},
           "id_by": {}, "r1_ok": {}, "r1_all": True, "th": {}}
    fstat = {"rows": 0, "trials": 0}
    notes_eval, r0_recs, prim = [], {}, {}
    n_sub_req = args.n_eval
    r2_all = []
    for ei in range(len(P.ensembles)):
        name, branch, nE = P.ensembles[ei]
        n_sub = min(n_sub_req if n_sub_req is not None else (nE if P.smoke else 20), nE)
        say(f"# ensemble {name}: rebuilding {n_sub} of {nE} evaluation arrays")
        E = eval_ensemble(P, dev, lw, ei, n_sub)
        r1v = r1_check(E)
        chk.scaled("R1: r - u equals x-bar (E9's input stream) times one value per group (rebuilt arrays, relative)",
                   r1v, 0.0, 1e-9, name, scale=1.0)
        pos = fault_positions(P, ei, nE)
        for trt in READS:
            cx = Conf(P, ei, trt)
            if cx.Z is None:
                continue
            cx.laws = laws[trt]
            cx.cal = cal[trt]
            check_conf_records(chk, P, cx, tabs, ties, own, say)
            own["th"][cx.tag] = cx.th
            own["r1_ok"][cx.tag] = r1v <= 1e-9
            own["r1_all"] &= r1v <= 1e-9
            D = {"r": E[trt]["r"], "u": E[trt]["u"], "fr": E[trt]["fr"], "fu": E[trt]["fu"], "s": E["s"],
                 "xbar": E["xbar"]}
            D["xbP0"] = D["r"][:, 0] - D["u"][:, 0]                    # x-bar P0 stored at deployment
            chk.flag("evaluation: s(t0) = 1 on the rebuilt arrays, the ratio scale equal to the records",
                     bool(np.all(E["s"][:, 0] == 1.0)) and np.array_equal(E["s"], cx.Z["scales"][:n_sub]), cx.tag)
            acc = {}
            for ti, t in enumerate(P.t_grid):
                for ro in READOUTS:
                    H = check_eval_t(chk, P, cx, D, ro, ti, n_sub, acc)
                    if ti in P.fault_ti:
                        check_faults_t(chk, P, cx, D, E["X"], H, ro, ti, pos, n_sub, fstat)
                    del H
                say(f"#   {cx.tag} t/t0 {t:g}: rebuilt")
            compare_pooled(chk, P, cx, acc, n_sub)
            r2n = min(int(P.e92.r2_arrays), n_sub)
            r2v = acc.get("r2")
            if r2n == int(P.e92.r2_arrays):
                own["r2_by"][cx.tag] = r2v
                r2_all.append(r2v)
                chk.flag("R2: interpolated CUSUM counts within r2_tol of direct runs (first r2_arrays arrays, every t)",
                         r2v is not None and r2v <= P.e92.r2_tol, f"{cx.tag} {r2v}")
            chk.note(f"(info) {cx.tag}: R2 direct CUSUM runs on {r2n} arrays, largest |interp - direct| / direct",
                     f"{r2v:.4f}" if r2v is not None else "none")
            notes_eval.append(f"{cx.tag} {n_sub} of {cx.n_eval}")
            cx._sub = {}
            det = check_detection_records(chk, P, cx, tabs, ties, pos, say)
            idk = check_identities(chk, cx)
            own["id_by"][cx.tag] = idk
            own["id_ok"] &= idk
            if not P.smoke and ei == 0:
                keep = {k_: cx.Z[k_] for k_ in cx.keys
                        if re.match(r"^(band|probe)__(ratio|direct)__(cnt|any)$", k_)
                        or re.match(r"^det__(" + "|".join(E11_FAULTS) + r")__(ratio|direct)__(band__static|probe__steady)__"
                                    r"[^_]+__pf$", k_)}
                keep["scales"] = cx.Z["scales"]
                r0_recs[trt] = (keep, {k_: v_ for k_, v_ in cx.thr.items() if k_[0] in ("band", "probe")}, cx.th)
            if ei == P.primary:
                prim[trt] = {"cx": cx, "det": det,
                             "pdet": json.loads((P.run / "partial" / f"{cx.tag}.json").read_text(
                                 encoding="utf-8")).get("primary_det", {})}
            else:
                cx.Z.close()
        del E
    own["r2_ok"] = not chk.failed("R2")
    own["r2_max"] = max(r2_all) if r2_all and len(r2_all) == len(P.confs) and None not in r2_all else None
    chk.note("(note) calibration rebuilt from every calibration array", f"{P.n_cal} arrays, both read-noise treatments")
    chk.note("(note) evaluation arrays rebuilt at every t, with their fault trials", "; ".join(notes_eval))
    chk.note("(info) fault trials rebuilt", f"{fstat['trials']} trials over faults, readouts, t and configurations; "
             f"{fstat['rows']} fault, readout, t, rule and state blocks compared")
    prim_vals = check_primary(chk, P, tabs, prim, ties)
    for v in prim.values():
        v["cx"].Z.close()
    if P.smoke:
        chk.note("(note) R0 against E11's records", "not applicable to a smoke run (other sizes); identities at t0 checked")
    else:
        own["r0_ok"] = r0_compare(chk, P, r0_recs)
    check_partial_ok(chk, P, own)
    log_path = Path(args.log).resolve() if args.log else find_log(run, P.cj.get("runstamp", run.name))
    check_log(chk, P, tabs, log_path, prim_vals, own)
    zr = [r for r in tabs.raw["det_contrasts"] if r["excess_minus_band"] != ""
          and 0.0 < abs(fnum(r["excess_minus_band"])) < 1e-12]
    chk.flag("det_contrasts.csv: a paired excess minus the band's that is 0 is exactly 0 (integer counts)", not zr,
             f"{len(zr)} rows with 0 < |value| < 1e-12")
    chk.note("(info) BCa rows reproduced only with a near-tie resolution / tie-dominated / of",
             f"{ties.via_ties} / {ties.dominated} / {ties.n}"
             + (" (" + ", ".join(f"{k_} {v_}" for k_, v_ in ties.by_table.items()) + ")" if ties.by_table else "")
             + (f"; P1 claims with the jackknife over every evaluation array: {ties.p1_all_arrays}"
                if ties.p1_all_arrays else ""))
    chk.note("(info) run time of this check", f"{time.perf_counter() - t_start:.0f} s")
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
