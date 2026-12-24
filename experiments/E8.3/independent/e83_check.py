#!/usr/bin/env python3
"""E8.3 check R3: an independent check of one E8.3 run.

Written from experiments/E8.3/E8_3_protocol.md, the plan (experiments/E8.3/E8_3_config.py, E3_1_config.py,
E3_2_config.py and the run's config.json) and the modules the protocol names: the arrays, cells and
interval helpers of experiments/E3.1/E3_1_backtest_scale.py, the laws of E3_2_ratio_robustness.build_laws,
E8's estimator (E8_published_baselines.ewma_prev), E11's bca_p, window_top of E9_measured_statistics,
physics_params of E3_validity_domain_scan and the library (encodings, checksum). The E8.3 experiment
code is neither read nor imported.

Checks (one run directory, full or smoke; every size is read from the run's plan):
  1  plan and files: the plan of config.json against E8_3_config, E3_1_config, E3_2_config and the
     constants of the protocol (a smoke run lists its reduced sizes as a note); the hashed inputs of
     the run equal the files now; every output present; partial/<configuration>.json rows equal to
     the CSV rows; the row set of every CSV;
  2  calibration rebuilt from the calibration arrays (E3.1's build_array, branches 15/16, float32
     residuals): theta0, the age table theta(t) of both readouts, theta_p, the t0 streams and q_g,
     k_C, the four EWMA k, the CUSUM h for k = 0.35 and k = 1 (bisection with its bracket), FS and
     q_b; the stored calibration histograms of every class and of the age table, and the CUSUM
     calibration counts on the h grid; against the records, calibration.csv, fpr.csv and the log
     (--cal: every configuration in full, or the first and the primary one in full and the others
     for theta0, the age table, FS and q_g);
  3  statistics of every rule and readout rebuilt from the seeds for the first --n-eval evaluation
     arrays (every array of a smoke run, 20 otherwise) of every configuration at every t:
     exceedances per group, alarmed inferences, the sums of the signed statistic, the stored cells
     and the counts above them, the CUSUM counts on the h grid, q_g and P0 of the evaluation
     arrays; the pooled cells, the pooled CUSUM counts on the matched grid and the window-count
     histograms (exactly where every array is rebuilt, else the rebuilt arrays as a lower bound);
     the direct CUSUM runs of R2 against the interpolated grid;
  4  fault detection rebuilt for every trial whose array is among the rebuilt ones (every fault,
     fault time, readout, rule and state): the trial positions, the per-trial rates of the faulty
     and the fault-free stream, the first alarms, the randomized window power, the matched-rate
     detection and the shares of small and of floored device changes;
  5  from the stored records: the bootstrap weights (regenerated), the replicate factors and h, the
     stored-cell windows, every replicate and jackknife rate, the cells exact at every threshold,
     every row of fpr.csv (estimates, BCa and percentile intervals, spreads, thresholds, labels,
     matched factors, k*(n), gamma, the share at k*), contrasts.csv (BCa, p values), detection.csv
     (from the per-trial records), det_contrasts.csv (stage-2 percentile intervals, BCa of the
     excess against the band, p values), calibration.csv, primary.csv (Holm over seven, all present
     and finite); the budget, primary, R0, R2, R4 and calibration lines of the run log;
  6  R0: the t0 identities from the records, and for a full run band and probe of both readouts
     against the pinned E3.2 records and band (ratio) against the pinned E3.1 counts.

Readings of the protocol where it leaves a choice (stated so that a mismatch can be traced):
  - configuration index of the seeds of the bootstrap weights and of the fault positions: the
    position in the run's list of configurations; the weights are drawn in blocks (every
    calibration replicate, then every evaluation replicate) with integers(0, n, n) and bincount;
  - fault positions: for every device fault in the order of the fault table, five vectors of
    n_trials draws integers(0, bound, n_trials): array (index in the evaluation ensemble), row,
    column (a data column in [0, C) for data offsets and device faults, the group of the checksum
    column in [0, K) for checksum offsets; with these power-of-two bounds a draw in [0, C) divided
    by m gives the same groups), device of the pair (0: positive), sign (0: +1); the column faults
    have one trial per evaluation array (group 0);
  - a fault changes the stored float32 residual (and checksum output and probe residual) by the
    float64 shift of the protocol, without a second rounding; the device fault's drift factor is
    exp(-nu ln t) (E4); the outputs read 0 by the column faults (y_ck, y_0, P_ck, P_0col) are
    rounded to float32 as E3 stores outputs (these three choices, and the order of the operations
    of the CUSUM inputs, differ in the last bits only and are not distinguished by a smoke run);
  - FS: twice the largest |X M(t0)| of the float64 outputs of all C + K logical columns, all
    inferences and all calibration arrays (E4); q_b = FS / 2^b;
  - q_g: RMS over the t0 stream of the group's float32 residual (both readouts, s(t0) = 1);
  - sigma_p0: the t0 value of sig_abs of probe_<readout> from build_laws (equal for both readouts,
    E[s^2](t0) = 1);
    x_n of cusum_t0 with the ratio readout is (s r_n - x-bar_n P0) / sigma_p0 (P0 unscaled);
  - EWMA: the healthy and the steady estimators are E8's ewma_prev; onset starts from the healthy
    state before inference 0 of the last pass and runs one pass over the faulty stream; the pooled
    estimator is fed the mean over the K groups of z^2 with the faulty group's z^2 replaced; the
    k are compared at 1e-12 (relative), as the run's filter rounds differently;
  - sums s1, s2 of the records: of the signed statistic over its threshold, that is z / q_b for
    exact equality, z / threshold for the constant rules and the band, (z / q_g) / threshold for
    the per-group bands, the probe statistic / threshold, (z / sqrt(v)) / k for the EWMA rules, and
    the CUSUM input x_n itself for the CUSUM rules (no threshold divides it);
  - stored cells: the E3.1 cells of the statistic at the threshold times the log-spaced edges
    (scalar thresholds), of the statistic over the threshold at the edges (band_g_add); the window
    of a rule is E3.2's window rule applied to every replicate and jackknife factor of the
    calibration entries the rule uses at any t (and 1); hb/mb are the window cells and the count
    above them, of every value and of the maximum over the groups of an inference;
  - replicates of the age-table rules: q* from the calibration cells of the entry used at t;
    CUSUM: the weighted calibration counts on the 25-point grid, the first grid point whose count
    is at most FPR0 times the weight sum times N K, log-linear between it and the point before;
    evaluation counts linear in log h between neighbouring grid points; eval_only rules keep their
    threshold, their calibration jackknife in a contrast is their estimate;
  - matched factor: quantile_from_hist of the pooled fault-free cells at 1 - FPR0, empty unless
    strictly inside (1/4, 4); CUSUM: the first of the 33 grid points h 2^(j/4) whose pooled count
    is at most FPR0 n N K, linear in log count and log h between it and the point before (a count
    of 0 there gives the point before), empty when the first point is already at most or the last
    above; the matched detection of a trial is recomputed at factor times threshold (band_g_add:
    statistic over its per-group threshold above the factor; CUSUM: a run at h times the factor);
  - k*(n): the smallest k >= 1 whose share of fault-free windows (pooled over the evaluation
    ensemble) with at least k alarms is at most window_alpha (n + 1 allowed), gamma = (window_alpha
    - share(>= k*)) / share(= k* - 1); the power of a stream is the mean over its windows of 1
    (count >= k*), gamma (count = k* - 1) or 0, for the faulty and the fault-free stream alike;
  - first alarm: 0-based index, N when there is none; "within n": index < n (with N < 1000, as in a
    smoke run, a trial without an alarm counts as within 1000); latencies empty for steady;
  - cusum_probe: x = sc (r - x-bar P(t)) / (sigma_p0 rho_p(t)), one division (also in the faults);
    cusum_band: ((z - x-bar P0) / sigma_p0) / rho(t);
  - detection intervals: a replicate is the trial mean with each trial weighted by the stage-2
    weight of its array, percentile 95 %; the excess against the band is formed per trial (the
    same trials); its BCa uses the leave-one-array-out jackknife over every evaluation array (over
    the arrays holding trials where only that reproduces a row; such rows are counted), its p
    value E11's bca_p; P1 the same for the per-trial difference of the randomized window power at
    n = 10, from the direct records (the ratio records are checked equal at t0); P2 to P4 are the
    contrasts.csv rows of the false-alarm rate at the last t;
  - device faults: share_floored is the share of trials with g0 + sign delta < g0_floor, the floor
    applied (records key floored), share_change_below_0.05 that with |g_new - g0| < 0.05;
  - BCa and p values are first recomputed as they stand; where they differ, replicate values within
    1e-12 of the estimate or of 0 (absolute for rates and shares, whose distinct values differ by
    far more; relative above 1) may count as below, tie or above (both computations round
    differently), the row passes if one resolution reproduces it, and such rows are counted in an
    (info) line; a row with more than 200 such replicates is tie-dominated (its exact difference is
    0) and only its estimate is checked to lie in the replicates' range;
  - primary configuration: index primary_configuration of the plan's list (the last one of a smoke
    run); Holm's step-down adjustment over the seven claims, of the run's p values once each has
    been reproduced;
  - R2 direct runs: on the first r2_arrays evaluation arrays (where rebuilt), the counts pooled over
    them at the smallest and largest bootstrap h against the interpolated grid, |interp - direct| /
    direct, largest over rules, readouts and t.

Usage (from the repository root):
  python3 -B experiments/E8.3/independent/e83_check.py --run results/E8.3/<runstamp>
         [--n-eval N] [--cal all|ends] [--log FILE]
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

from pcm_drift import checksum, encodings  # noqa: E402
from pcm_drift.provenance import present_names, same_version  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_2_config import E32Config  # noqa: E402
from E8_3_config import (CONFIGURATIONS as PLAN_CONFS, FAULTS as PLAN_FAULTS,  # noqa: E402
                         READOUTS as PLAN_READOUTS, RULES as PLAN_RULES, E83Config)
from E3_validity_domain_scan import physics_params  # noqa: E402
from E3_1_backtest_scale import (bca_interval, build_array, edges_of, hist_counts,  # noqa: E402
                                 percentile_interval, quantile_from_hist, spreads)
from E3_2_ratio_robustness import build_laws  # noqa: E402
from E8_published_baselines import ewma_prev  # noqa: E402
from E9_measured_statistics import window_top  # noqa: E402
from E11_false_alarm_control import bca_p  # noqa: E402

# ----------------------------------------------------------------------------------------
# what the protocol fixes
# ----------------------------------------------------------------------------------------
ENC, M_, C_ = "b", 16, 1
SIGMA_GRID = (0.005, 0.01, 0.02, 0.04)
T_GRID_FULL = tuple(float(10 ** k) for k in range(9))
FPR0 = 0.01
READOUTS = ("ratio", "direct")
PROTOCOL_CONFS = ((0.005, 0), (0.01, 0), (0.02, 0), (0.04, 0), (0.02, 500))
PROTOCOL_RULES = (
    ("exact6", "exact"), ("exact8", "exact"), ("exact10", "exact"),
    ("const_t0", "const"), ("const_eol", "const"), ("const_age", "const"), ("const_age_prev", "const"),
    ("const_age_next", "const"),
    ("band", "band"), ("band_g", "band_g"), ("band_g_add", "band_g_add"), ("probe", "probe"),
    ("ewma_g6", "ewma"), ("ewma_g10", "ewma"), ("ewma_p6", "ewma"), ("ewma_p10", "ewma"),
    ("cusum_t0", "cusum"), ("cusum_band", "cusum"), ("cusum_probe", "cusum"), ("cusum_probe_k1", "cusum"),
)
PROTOCOL_FAULTS = (
    ("data_offset_0.3", "data_offset", 0.3), ("data_offset_1", "data_offset", 1.0),
    ("data_offset_3", "data_offset", 3.0),
    ("checksum_offset_0.1", "checksum_offset", 0.1), ("checksum_offset_0.3", "checksum_offset", 0.3),
    ("checksum_offset_1", "checksum_offset", 1.0),
    ("device_0.3", "device", 0.3), ("device_0.95", "device", 0.95),
    ("checksum_column_open", "column", 0.0), ("data_column_open", "column", 0.0),
)
DEVICE_FAULT_KINDS = ("data_offset", "checksum_offset", "device")
EVAL_ONLY = ("exact6", "exact8", "exact10", "band_g_add")
STATES = {**{n: ("static",) for n in ("exact6", "exact8", "exact10", "const_t0", "const_eol", "const_age",
                                       "const_age_prev", "const_age_next", "band", "band_g", "band_g_add")},
          **{n: ("onset", "steady") for n in ("probe", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10",
                                               "cusum_probe", "cusum_probe_k1")},
          "cusum_t0": ("onset",), "cusum_band": ("onset",)}
# the calibration class of every two-stage threshold rule (the age-table rules use the table's entries)
CLASS_OF = {"const_t0": "plain", "band": "plain", "band_g": "group", "probe": "probe",
            "ewma_g6": "ewma_g6", "ewma_g10": "ewma_g10", "ewma_p6": "ewma_p6", "ewma_p10": "ewma_p10"}
AGE_RULES = ("const_eol", "const_age", "const_age_prev", "const_age_next")
CUSUM_K = {"cusum_t0": "k", "cusum_band": "k", "cusum_probe": "k", "cusum_probe_k1": "k1"}
CLASSES = ("plain", "probe", "group", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10")
PROTOCOL_E83 = dict(encoding="b", m=16, c=1, adc_bits=[6, 8, 10], ewma_shifts=[6, 10], ewma_passes=3,
                    cusum_k=0.35, cusum_k_large=1.0, h_lo=0.9, h_hi=1.0 / 0.9, n_h=25, hm_exp=[-8, 24, 4],
                    h_bisect=50, h_min=0.3, h_max=200.0, seed_base=20261229, branch_stream_cal=83,
                    branch_stream_eval=84, branch_bootstrap=85, branch_fault=86, latency_n=[10, 100, 1000],
                    window_n=[10, 100], window_alpha=0.01, primary_configuration=4, r2_tol=0.02,
                    r0_e32_run="20261220_1145", r0_e31_run="20261220_0404")
PROTOCOL_E83_FULL = dict(n_cal=500, n_eval=500, n_stream0=2000, n_trials=2000, r2_arrays=20,
                         fault_t=[1.0, 10.0, 1e2, 1e4, 1e6, 1e8])
PROTOCOL_E31 = dict(branch_cal_device=15, branch_cal_inputs=16, branch_eval_device=25, branch_eval_inputs=26,
                    hist_lo=0.25, hist_hi=4.0, hist_bins=2048, ci_level=0.95, window_lo=0.9, window_hi=1.1,
                    fpr_budget_ucb=0.015)
PROTOCOL_E31_FULL = dict(n_mvm=2000, n_boot=2000)
OUTPUTS = ("config.json", "fpr.csv", "contrasts.csv", "detection.csv", "det_contrasts.csv", "calibration.csv",
           "primary.csv")
CODE_UNDER_TEST = "experiments/E8.3/E8_3_rule_comparison.py"
THIS_SCRIPT = "experiments/E8.3/independent/e83_check.py"
R0_E32 = "results/E3.2/{run}/records/b_s{sig:g}_m16_c1_ratio.npz"
R0_E31 = "results/E3.1/{run}/counts/b_s0.02_m16_c1_ratio.npz"
PRIMARY = (("P1", "both"), ("P2", "ratio"), ("P3", "ratio"), ("P4", "ratio"),
           ("P2", "direct"), ("P3", "direct"), ("P4", "direct"))
PRIMARY_RULE = {"P2": "cusum_probe", "P3": "band_g_add", "P4": "const_age"}

TOL_REC = 1e-12       # values recomputed from the records (relative, or scaled to the block)
TOL_SUM = 1e-10       # sums of the signed statistic (scaled to the largest |value| of the block)
TOL_K = 1e-12         # EWMA k, k_C and quantiles of other summation orders (relative)
TOL_H = 1e-9          # CUSUM h from 50 bisection steps (relative)
TOL_TIE = 1e-12       # replicate values this close (relative) to the estimate or to 0 are near ties
TOL_LOG4 = 5.01e-5    # values printed to four decimals in the run log
TOL_LOG5 = 5.01e-6    # values printed to five decimals
TOL_LOG6 = 5.01e-6    # values printed with six significant digits (relative)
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

    def count(self, name, n_bad, n, where=""):
        """n compared items of which n_bad fail (computed by the caller)."""
        it = self._item(name, "flag")
        it["n"] += n
        it["bad"] += n_bad
        if n_bad and not it["where"]:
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


def tag_of(sig, first):
    return f"b_s{sig:g}_m16_c1" + (f"_eval{first}" if first else "")


def conf_label(sig, first):
    return f"{sig:g}/{first}"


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
        self.jk_empty = 0


def compare_bca(chk, name, boot, est, jks, level, ref_lo, ref_hi, ref_p, ties, where, tol=1e-10, name_p=None):
    """BCa interval (and p value when ref_p is not None) against the run's, with near-tie resolutions."""
    boot = np.asarray(boot, dtype=float)
    ties.n += 1
    lo, hi = bca_interval(boot, est, jks, level)
    p = bca_p(boot, est, jks) if ref_p is not None else None
    scale = max(float(np.max(np.abs(boot))) if boot.size else 0.0, abs(est), abs(ref_lo), abs(ref_hi), 1e-300)

    def close(a, b):
        return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol * max(scale, 1e-4)

    def closep(a, b):
        return abs(a - b) <= 1e-9 * max(abs(b), 1e-300) or abs(a - b) <= 1e-12

    ok_i = close(lo, ref_lo) and close(hi, ref_hi)
    ok_p = True if ref_p is None else closep(p, ref_p)
    if not (ok_i and ok_p):
        B = len(boot)
        t = TOL_TIE * max(scale, 1.0)
        n_lt = int(np.sum(boot < est - t))
        n_near = int(np.sum(np.abs(boot - est) <= t))
        m_lt = int(np.sum(boot < -t))
        m_near = int(np.sum(np.abs(boot) <= t))
        if n_near > MAX_NEAR or m_near > MAX_NEAR:
            ties.dominated += 1
            chk.flag(name + " (tie-dominated rows: estimate inside the replicates' range)",
                     float(np.min(boot)) - t <= est <= float(np.max(boot)) + t, where)
            return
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
        if ok_i and ok_p:
            ties.via_ties += 1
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
        self.e31 = from_plan(E31Config, p["e31"])
        self.e32 = from_plan(E32Config, p["e32"])
        self.e83 = from_plan(E83Config, p["e83"])
        self.t_grid = [float(t) for t in p["t_grid"]]
        self.confs = [(float(s), int(f)) for s, f in p["configurations"]]
        self.rules = [tuple(r) for r in p["rules"]]
        self.faults = [(str(f), str(k), float(d)) for f, k, d in p["faults"]]
        self.smoke = bool(p.get("smoke", self.cj.get("cli_args", {}).get("smoke", False)))
        self.N = int(self.e31.n_mvm)
        self.K = 128 // M_
        self.T = len(self.t_grid)
        self.primary = min(int(self.e83.primary_configuration), len(self.confs) - 1)
        self.fault_ti = [self.t_grid.index(float(t)) for t in self.e83.fault_t if float(t) in self.t_grid]
        self.B = int(self.e31.n_boot)


def check_plan(chk, P):
    cfg = E1Config()
    chk.flag("plan: rules equal the protocol's table and E8_3_config.RULES",
             P.rules == list(PROTOCOL_RULES) and tuple(PLAN_RULES) == PROTOCOL_RULES)
    chk.flag("plan: faults equal the protocol's list and E8_3_config.FAULTS",
             P.faults == [tuple(f) for f in PROTOCOL_FAULTS] and tuple(tuple(f) for f in PLAN_FAULTS) == PROTOCOL_FAULTS)
    chk.flag("plan: readouts ratio and direct (E8_3_config.READOUTS)", tuple(PLAN_READOUTS) == READOUTS)
    chk.flag("plan: E8_3_config.CONFIGURATIONS equal the protocol's five", tuple(PLAN_CONFS) == PROTOCOL_CONFS)
    chk.flag("plan: geometry R = C = 128, m = 16, K = 8 (E1Config)", cfg.R == 128 and cfg.C == 128 and P.K == 8)
    smoke_keys = {"e83": ("n_cal", "n_eval", "fault_t", "n_trials", "r2_arrays"), "e31": ("n_mvm", "n_boot"),
                  "e32": ("n_ref_mc",)}
    reduced = []
    for key, cls in (("e83", E83Config), ("e31", E31Config), ("e32", E32Config)):
        ref = jnorm(dataclasses.asdict(cls()))
        got = P.raw[key]
        diff = sorted(k for k in set(ref) | set(got) if ref.get(k) != got.get(k))
        allowed = smoke_keys[key] if P.smoke else ()
        bad = [k for k in diff if k not in allowed]
        chk.flag(f"plan: {key} of config.json equals its config module (smoke sizes aside)", not bad, ", ".join(bad))
        reduced += [f"{key}.{k} {got.get(k)}" for k in diff if k in allowed]
    chk.flag("plan: config.json 'config' equals the plan's e83", jnorm(P.cj.get("config")) == P.raw["e83"])
    for k, v in PROTOCOL_E83.items():
        chk.flag("plan: E8.3 constants of the protocol", jnorm(P.raw["e83"].get(k)) == jnorm(v), k)
    for k, v in PROTOCOL_E31.items():
        chk.flag("plan: E3.1 constants of the protocol (branches, cells, level, budget)",
                 jnorm(P.raw["e31"].get(k)) == jnorm(v), k)
    if P.smoke:
        chk.note("(note) smoke run: reduced sizes", "; ".join(reduced) + f"; t grid {P.t_grid}; configurations "
                 f"{[conf_label(*c) for c in P.confs]}")
        chk.flag("plan: smoke time grid inside the protocol's grid, t0 first, ascending",
                 all(t in T_GRID_FULL for t in P.t_grid) and P.t_grid[:1] == [1.0] and P.t_grid == sorted(P.t_grid))
        chk.flag("plan: smoke configurations from the grid, the first with evaluation arrays 0 ...",
                 all(s in SIGMA_GRID for s, f in P.confs) and P.confs[0][1] == 0
                 and all(f in (0, P.e83.n_eval) for s, f in P.confs))
    else:
        for k, v in PROTOCOL_E83_FULL.items():
            chk.flag("plan: E8.3 sizes of the protocol (full run)", jnorm(P.raw["e83"].get(k)) == jnorm(v), k)
        for k, v in PROTOCOL_E31_FULL.items():
            chk.flag("plan: E3.1 sizes of the protocol (full run)", jnorm(P.raw["e31"].get(k)) == jnorm(v), k)
        chk.flag("plan: time grid 10^0 ... 10^8", P.t_grid == list(T_GRID_FULL))
        chk.flag("plan: configurations equal the protocol's five", [tuple(c) for c in P.confs] == list(PROTOCOL_CONFS))
    chk.flag("plan: fault times on the time grid", len(P.fault_ti) == len(P.e83.fault_t) and len(P.fault_ti) > 0)
    chk.flag("plan: the windows divide the stream (N multiple of every n)",
             all(P.N % int(n) == 0 for n in P.e83.window_n))


def check_hashes(chk, P):
    """Every hashed input of the run, except the experiment code (not read here) and this script, has
    the hash recorded at the start of the run."""
    rec = present_names(P.cj.get("input_sha256", {}))
    bad, n = [], 0
    for k, v in rec.items():
        if k in (CODE_UNDER_TEST, THIS_SCRIPT):
            continue
        n += 1
        if not same_version(REPO, k, v):
            bad.append(k)
    chk.flag("files: hashed inputs of the run (plan, protocol, E3.2/E3.1/E3/E1/E9/E10/E11 modules, library) "
             "equal the files or a version of them in the history", n > 0 and not bad, ", ".join(bad) or "none recorded")
    for need in ("experiments/E8.3/E8_3_config.py", "experiments/E8.3/E8_3_protocol.md", "experiments/E3.1/E3_1_backtest_scale.py",
                 "experiments/E3.2/E3_2_ratio_robustness.py", "experiments/E11/E11_false_alarm_control.py",
                 "src/pcm_drift/encodings.py", "src/pcm_drift/checksum.py", "src/pcm_drift/model.py"):
        chk.flag("files: the inputs used here are among the run's hashed inputs", need in rec, need)
    chk.flag("files: the experiment code is among the run's hashed inputs", CODE_UNDER_TEST in rec)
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
        cf = lambda r: (float(r["sigma_nu"]), int(r["eval_first"]))  # noqa: E731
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
    out = ["plain", "probe", "group", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10"]
    out = [(c, "both", 1.0) for c in out]
    for ro in READOUTS:
        out += [("age_table", ro, t) for t in P.t_grid]
    out += [("cusum_h_k0.35", "both", 1.0), ("cusum_h_k1", "both", 1.0)]
    out += [(f"adc_lsb_{b}", "both", 1.0) for b in P.e83.adc_bits]
    return out


def check_files_and_rows(chk, P, tabs):
    run = P.run
    chk.flag("files: every output present (config.json and the six CSV files)", not tabs.missing,
             ", ".join(tabs.missing))
    for s, f in P.confs:
        chk.flag("files: records/<configuration>.npz and partial/<configuration>.json of every configuration",
                 (run / "records" / f"{tag_of(s, f)}.npz").exists() and (run / "partial" / f"{tag_of(s, f)}.json").exists(),
                 tag_of(s, f))
    for n, d in tabs.dups.items():
        chk.flag("tables: no duplicate keys", d == 0, n)
    tg = [tkey(t) for t in P.t_grid]
    ft = [tkey(P.t_grid[i]) for i in P.fault_ti]
    names = [r[0] for r in P.rules]
    exp_f = {(s, f, rn, ro, t) for s, f in P.confs for rn in names for ro in READOUTS for t in tg}
    exp_c = {(s, f, ro, rn, met, t) for s, f in P.confs for ro in READOUTS for rn in names if rn != "band"
             for met in ("fpr", "alarm") for t in tg}
    exp_d = {(s, f, fl[0], ro, rn, st, t) for s, f in P.confs for fl in P.faults for ro in READOUTS for rn in names
             for st in STATES[rn] for t in ft}
    exp_k = {(s, f, c, ro, tkey(t)) for s, f in P.confs for c, ro, t in cal_classes(P)}
    for n, got, exp in (("fpr.csv", tabs.fpr, exp_f), ("contrasts.csv", tabs.con, exp_c),
                        ("detection.csv", tabs.det, exp_d), ("det_contrasts.csv", tabs.dco, exp_d),
                        ("calibration.csv", tabs.cal, exp_k)):
        chk.flag("tables: row set of every CSV (configurations x rules x readouts x t, faults x states)",
                 set(got) == exp, f"{n}: {len(set(got) - exp)} extra, {len(exp - set(got))} missing")
    chk.flag("tables: primary.csv has the seven claims in the protocol's order",
             [(r["claim"], r["readout"].split(" ")[0]) for r in tabs.raw["primary"]] == list(PRIMARY))
    # partial files: the rows of every configuration equal the CSV rows
    sv = lambda v: "" if v is None or v == "" else str(v)  # noqa: E731
    for s, f in P.confs:
        p = run / "partial" / f"{tag_of(s, f)}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for jk, n in (("fpr", "fpr"), ("contrasts", "contrasts"), ("detection", "detection"),
                      ("det_contrasts", "det_contrasts"), ("cal", "calibration")):
            rows = [r for r in tabs.raw[n] if (float(r["sigma_nu"]), int(r["eval_first"])) == (s, f)]
            js = d.get(jk, [])
            same = len(js) == len(rows) and all(set(a) <= set(b) and {k: sv(a.get(k)) for k in b} == dict(b)
                                                for a, b in zip(js, rows))
            chk.flag("files: partial/<configuration>.json rows equal the CSV rows", same, f"{tag_of(s, f)} {jk}")


# ----------------------------------------------------------------------------------------
# laws
# ----------------------------------------------------------------------------------------
def laws_of(P, sig, p, e3):
    from pcm_drift import model
    lw = build_laws((sig, M_, C_), e3, P.e32, p, P.t_grid)
    out = {"rho": {"ratio": np.asarray(lw["base"]["band_ratio"], float),
                   "direct": np.asarray(lw["base"]["band_direct"], float)},
           "rhop": {"ratio": np.asarray(lw["base"]["probe_ratio"], float),
                    "direct": np.asarray(lw["base"]["probe_direct"], float)},
           "sp0": {ro: float(lw["sig_abs"][f"probe_{ro}"][0]) for ro in READOUTS}}
    # E3.1's ratio law and the direct law straight from model.r_moments
    for ro, on in (("ratio", True), ("direct", False)):
        _, sd0 = model.r_moments(ENC, M_, 0.0, sig, p, on, lam_scale=C_)
        out[f"rho_model_{ro}"] = np.array([model.r_moments(ENC, M_, float(np.log(t)), sig, p, on, lam_scale=C_)[1] / sd0
                                           for t in P.t_grid])
    return out


# ----------------------------------------------------------------------------------------
# CUSUM
# ----------------------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------------------
# calibration rebuilt from the calibration arrays
# ----------------------------------------------------------------------------------------
def calibrate(P, cfg, e3, sig, si, lw, full, say):
    e83, e31 = P.e83, P.e31
    nc, N, K, R, T = int(e83.n_cal), P.N, P.K, cfg.R, P.T
    edges = edges_of(e31)
    nb = len(edges) + 1
    out = {"age": {ro: np.zeros(T) for ro in READOUTS},
           "age_hcal": {ro: np.zeros((nc, T, nb), np.int32) for ro in READOUTS}, "full": full}
    absz = {ro: np.empty((nc, N * K)) for ro in READOUTS}
    if full:
        r0 = np.empty((nc, N, K))
        xb0 = np.empty((nc, N))
        P0 = np.empty((nc, K))
    qg = np.empty((nc, K))
    fs = 0.0
    ones = np.ones((1, R))
    for ti, t in enumerate(P.t_grid):
        for a in range(nc):
            st, lay, X = build_array(ENC, sig, M_, C_, a, e31.branch_cal_device, e31.branch_cal_inputs, cfg, e3, N)
            M, _ = encodings.effective_matrix(st, lay, float(t), False, cfg)
            Y = X @ M
            r = checksum.residuals(Y, lay).astype(np.float32).astype(np.float64)
            s = encodings._ratio_scale(st, float(t), True)
            absz["ratio"][a] = np.abs(s * r).ravel()
            absz["direct"][a] = np.abs(r).ravel()
            if ti == 0:
                fs = max(fs, float(np.abs(Y).max()))
                X0 = np.random.default_rng(np.random.SeedSequence(
                    [e83.seed_base, e83.branch_stream_cal, a, si])).random((e83.n_stream0, R))
                r00 = checksum.residuals(X0 @ M, lay).astype(np.float32).astype(np.float64)
                qg[a] = np.sqrt((r00 * r00).mean(axis=0))
                if full:
                    r0[a] = r
                    xb0[a] = X.mean(axis=1)
                    P0[a] = checksum.residuals(ones @ M, lay).astype(np.float32).astype(np.float64)[0]
        for ro in READOUTS:
            th = float(np.quantile(absz[ro], 1.0 - FPR0))
            out["age"][ro][ti] = th
            thr = th * edges
            for a in range(nc):
                out["age_hcal"][ro][a, ti] = hist_counts(absz[ro][a], thr)
    del absz
    out["FS"] = 2.0 * fs
    out["theta0"] = float(out["age"]["ratio"][0])
    out["theta0_direct"] = float(out["age"]["direct"][0])
    out["qg"] = qg
    if not full:
        say(f"#   calibration {conf_label(sig, 0)}: theta0, age table, FS, q_g from {nc} arrays")
        return out
    th0 = out["theta0"]
    hc = {"plain": np.stack([hist_counts(np.abs(r0[a]), th0 * edges) for a in range(nc)])}
    g = np.abs(r0) / qg[:, None, :]
    out["kC"] = float(np.quantile(g, 1.0 - FPR0))
    hc["group"] = np.stack([hist_counts(g[a], out["kC"] * edges) for a in range(nc)])
    del g
    pr = np.abs(r0 - xb0[:, :, None] * P0[:, None, :])
    out["thp"] = float(np.quantile(pr, 1.0 - FPR0))
    hc["probe"] = np.stack([hist_counts(pr[a], out["thp"] * edges) for a in range(nc)])
    del pr
    z2 = r0 * r0
    out["k"] = {}
    for sh in e83.ewma_shifts:
        vg = ewma_prev(np.transpose(z2, (0, 2, 1)), int(sh), int(e83.ewma_passes))
        u = np.abs(r0) / np.sqrt(np.transpose(vg, (0, 2, 1)))
        del vg
        nm = f"ewma_g{sh}"
        out["k"][nm] = float(np.quantile(u, 1.0 - FPR0))
        hc[nm] = np.stack([hist_counts(u[a], out["k"][nm] * edges) for a in range(nc)])
        vp = ewma_prev(z2.mean(axis=2), int(sh), int(e83.ewma_passes))
        u = np.abs(r0) / np.sqrt(vp[:, :, None])
        nm = f"ewma_p{sh}"
        out["k"][nm] = float(np.quantile(u, 1.0 - FPR0))
        hc[nm] = np.stack([hist_counts(u[a], out["k"][nm] * edges) for a in range(nc)])
        del u, vp
    del z2
    out["hcal"] = hc
    # CUSUM at t0: x = (z - x-bar P0) / sigma_p0, equal for both readouts at t0
    if lw["sp0"]["ratio"] != lw["sp0"]["direct"]:
        say("#   sigma_p0 differs between the readouts; the ratio value is used for the calibration")
    xt = np.ascontiguousarray(np.transpose((r0 - xb0[:, :, None] * P0[:, None, :]) / lw["sp0"]["ratio"], (1, 0, 2)))
    del r0
    tot = nc * N * K
    lf = np.log(np.exp(np.linspace(np.log(e83.h_lo), np.log(e83.h_hi), int(e83.n_h))))
    out["h"], out["bracket"], out["cal_counts"] = {}, {}, {}
    for kk, kv in (("k", float(e83.cusum_k)), ("k1", float(e83.cusum_k_large))):
        def rate(h):
            return float(cusum_run(xt, kv, np.array([[[h]]]))[0].sum()) / tot
        out["bracket"][kk] = (rate(e83.h_min), rate(e83.h_max))
        lo, hi = math.log(e83.h_min), math.log(e83.h_max)
        for _ in range(int(e83.h_bisect)):
            mid = 0.5 * (lo + hi)
            if rate(math.exp(mid)) <= FPR0:
                hi = mid
            else:
                lo = mid
        h = math.exp(hi)
        out["h"][kk] = h
        cnt, _, _ = cusum_run(xt, kv, (h * np.exp(lf))[:, None, None])
        out["cal_counts"][kk] = cnt.sum(axis=-1).T          # (n_cal, n_h)
    del xt
    say(f"#   calibration {conf_label(sig, 0)}: every threshold from {nc} arrays")
    return out


# ----------------------------------------------------------------------------------------
# one configuration: context and the checks from its records
# ----------------------------------------------------------------------------------------
class Conf:
    def __init__(self, P, ci, sig, first):
        self.ci, self.sig, self.first = ci, sig, first
        self.si = SIGMA_GRID.index(sig)
        self.tag = tag_of(sig, first)
        self.label = conf_label(sig, first)
        self.path = P.run / "records" / f"{self.tag}.npz"
        self.n_eval, self.n_cal = int(P.e83.n_eval), int(P.e83.n_cal)
        self.Z = np.load(self.path) if self.path.exists() else None
        self.keys = set(self.Z.files) if self.Z is not None else set()
        self.cal = None
        self.est, self.boot, self.jkc, self.jke = {}, {}, {}, {}
        self.mf, self.kst, self.thr, self.win = {}, {}, {}, {}

    def sub(self, k, n):
        """The first n evaluation arrays of a record, decompressed once."""
        if not hasattr(self, "_sub"):
            self._sub = {}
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
    """The calibration entry that sets the threshold of a two-stage threshold rule at every t."""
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
    """Scalar threshold of a rule (nan for band_g_add, whose threshold is per group)."""
    c = cx.th
    if kind == "exact":
        return c["FS"] / 2 ** int(rn[5:])
    if rn == "const_t0":
        return c["theta0"]
    if kind == "const":
        e = entries_of(rn, ro, P.T)[ti]
        return float(c["age"][ro][e[2]])
    if kind == "band":
        return c["theta0"] * cx.laws["rho"][ro][ti]
    if kind == "band_g":
        return c["kC"] * cx.laws["rho"][ro][ti]
    if kind == "band_g_add":
        return math.nan
    if kind == "probe":
        return c["thp"] * cx.laws["rhop"][ro][ti]
    if kind == "ewma":
        return c["k"][rn]
    if kind == "cusum":
        return c["h"][CUSUM_K[rn]]
    raise KeyError(rn)


def check_conf_records(chk, P, cx, tabs, ties, say):
    Z = cx.Z
    e83, e31 = P.e83, P.e31
    B, N, K, T = P.B, P.N, P.K, P.T
    nE, nC = cx.n_eval, cx.n_cal
    edges = edges_of(e31)
    log_e = np.log(edges)
    mid = e31.hist_bins // 2
    lev = e31.ci_level
    lf_ref = np.linspace(np.log(e83.h_lo), np.log(e83.h_hi), int(e83.n_h))
    hm_ref = 2.0 ** (np.arange(e83.hm_exp[0], e83.hm_exp[1] + 1) / e83.hm_exp[2])
    chk.rel("records: t_rel equals the time grid", Z["t_rel"], np.array(P.t_grid), TOL_REC, cx.tag)
    chk.rel("records: log_edges equal E3.1's cells (log of edges_of)", Z["log_edges"], log_e, TOL_REC, cx.tag)
    chk.rel("records: h grid, 25 log-spaced factors on [0.9, 1/0.9]", Z["h_factors"], np.exp(lf_ref), TOL_REC, cx.tag)
    chk.rel("records: matched h grid, 2^(j/4), j = -8 ... 24", Z["h_matched_factors"], hm_ref, TOL_REC, cx.tag)
    lf = np.log(Z["h_factors"])
    lhm = np.log(Z["h_matched_factors"])
    j_one = int(np.argmin(np.abs(lf)))
    m_one = int(np.argmin(np.abs(lhm)))
    # bootstrap weights
    g = np.random.default_rng(np.random.SeedSequence([e83.seed_base, e83.branch_bootstrap, cx.ci]))
    wc = np.stack([np.bincount(g.integers(0, nC, nC), minlength=nC) for _ in range(B)])
    we = np.stack([np.bincount(g.integers(0, nE, nE), minlength=nE) for _ in range(B)])
    chk.exact("records: bootstrap weights regenerated (SeedSequence([seed_base, 85, configuration index]), blocks)",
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
    if cx.cal is not None:
        CL = cx.cal
        for ro in READOUTS:
            chk.exact("calibration: age-table histograms of every calibration array and t (rebuilt)",
                      CL["age_hcal"][ro], Z[f"age_table__{ro}__hcal"], f"{cx.tag} {ro}")
            chk.rel("calibration: age table theta(t) per readout (rebuilt, numpy quantile)", CL["age"][ro],
                    Z[f"age_table__{ro}__value"], TOL_K, f"{cx.tag} {ro}")
        chk.rel("calibration: q_g of the calibration arrays (separate t0 stream, branch 83)", CL["qg"], Z["q_group_cal"],
                TOL_REC, cx.tag)
        chk.rel("calibration: FS = 2 max |X M(t0)| over the calibration arrays", CL["FS"], Z["FS"], TOL_REC, cx.tag)
        chk.rel("calibration: theta0 equal for both readouts at t0", CL["theta0"], CL["theta0_direct"], 0.0, cx.tag)
        if CL["full"]:
            for cl in CLASSES:
                chk.exact("calibration: class histograms of every calibration array (rebuilt)", CL["hcal"][cl],
                          Z[f"class_{cl}__hcal"], f"{cx.tag} {cl}")
            for kk in ("k", "k1"):
                chk.rel("calibration: CUSUM h, bisection in log h on [h_min, h_max], 50 steps", CL["h"][kk],
                        Z[f"h_star_{kk}"], TOL_H, f"{cx.tag} {kk}")
                br = CL["bracket"][kk]
                chk.flag("calibration: [h_min, h_max] brackets FPR0 (rate above at h_min, at most at h_max)",
                         br[0] > FPR0 >= br[1], f"{cx.tag} {kk} {br}")
                chk.exact("calibration: CUSUM calibration counts on the h grid (rebuilt)", CL["cal_counts"][kk],
                          Z[f"cusum_cal_counts_{kk}"].astype(np.int64), f"{cx.tag} {kk}")
    # thresholds: rebuilt where available, else the run's (checked through the rebuilt counts)
    th = {"FS": float(Z["FS"]), "theta0": float(Z["age_table__ratio__value"][0]),
          "age": {ro: np.asarray(Z[f"age_table__{ro}__value"], float) for ro in READOUTS},
          "h": {kk: float(Z[f"h_star_{kk}"]) for kk in ("k", "k1")}}
    calrow = lambda c: fnum(tabs.cal.get((cx.sig, cx.first, c, "both", tkey(1.0)), {}).get("value"))  # noqa: E731
    th["kC"], th["thp"] = calrow("group"), calrow("probe")
    th["k"] = {f"ewma_{s}{sh}": calrow(f"ewma_{s}{sh}") for s in ("g", "p") for sh in e83.ewma_shifts}
    if cx.cal is not None:
        CL = cx.cal
        th.update(FS=CL["FS"], theta0=CL["theta0"], age=CL["age"])
        if CL["full"]:
            th.update(kC=CL["kC"], thp=CL["thp"], k=dict(CL["k"]), h=dict(CL["h"]))
    cx.th = th
    # calibration.csv
    for c, ro, t in cal_classes(P):
        r = tabs.cal.get((cx.sig, cx.first, c, ro, tkey(t)))
        if r is None:
            continue
        if c == "plain":
            v, q = th["theta0"], qf["plain"][0]
        elif c == "probe":
            v, q = th["thp"], qf["probe"][0]
        elif c == "group":
            v, q = th["kC"], qf["group"][0]
        elif c.startswith("ewma"):
            v, q = th["k"][c], qf[c][0]
        elif c == "age_table":
            ti = P.t_grid.index(t)
            v, q = float(th["age"][ro][ti]), qf[("age", ro, ti)][0]
        elif c.startswith("cusum_h"):
            kk = "k" if c.endswith("0.35") else "k1"
            v, q = th["h"][kk], None
        else:
            v, q = th["FS"] / 2 ** int(c.split("_")[-1]), None
        tol = TOL_H if c.startswith("cusum_h") else TOL_K
        chk.rel("calibration.csv: values (theta0, theta_p, k_C, k, theta(t), h, q_b)", v, fnum(r["value"]), tol,
                f"{cx.tag} {c} {ro} {t:g}")
        if c.startswith("cusum_h"):
            lo, hi = percentile_interval(Z[f"h_boot_{kk}"], lev)
        elif q is None:
            lo, hi = math.nan, math.nan
        else:
            pl, ph = percentile_interval(q, lev)
            lo, hi = v * pl, v * ph
        chk.rel("calibration.csv: percentile intervals (value times the replicate factors; h replicates)",
                [lo, hi], [fnum(r["ci_lo"]), fnum(r["ci_hi"])], 1e-10, f"{cx.tag} {c} {ro} {t:g}")
    # every rule and readout
    tot_a = float(N * K)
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
            if rn in EVAL_ONLY:
                for met in ("fpr", "alarm"):
                    b = (we @ exact[met]) / (wsum[:, None] * den[met])
                    cx.boot[(rn, ro, met)] = b
                    chk.scaled("records: replicate rates of the eval_only rules (stage-2 weights, fixed threshold)",
                               b, Z[pre + f"{met}_boot"], TOL_REC, f"{cx.tag} {rn} {ro} {met}")
                    cx.jkc[(rn, ro, met)] = None
            elif kind == "cusum":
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
                chk.flag("R2: every replicate and jackknife h inside the h grid",
                         bool(np.all(np.isfinite(fa)) and fa.min() >= Z["h_factors"][0] and fa.max() <= Z["h_factors"][-1]),
                         f"{cx.tag} {rn}")
                hc = {"fpr": Z[pre + "hcnt"].astype(np.float64), "alarm": Z[pre + "hany"].astype(np.float64)}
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
                j_lo, j_hi = window_rule(qa, log_e, e31.window_lo, e31.window_hi)
                cx.win[(rn, ro)] = (j_lo, j_hi)
                hb = {"fpr": Z[pre + "hb"].astype(np.int64), "alarm": Z[pre + "mb"].astype(np.int64)}
                ha = {"fpr": Z[pre + "hb_above"].astype(np.int64), "alarm": Z[pre + "mb_above"].astype(np.int64)}
                chk.exact("records: width of the stored cells (E3.2's window rule over the entries used)",
                          np.array(hb["fpr"].shape[-1]), np.array(j_hi - j_lo + 2), f"{cx.tag} {rn} {ro}")
                chk.flag("R2: every replicate and jackknife factor inside the stored cells",
                         bool(edges[j_lo - 1] < qa.min() and qa.max() <= edges[j_hi + 1]), f"{cx.tag} {rn} {ro}")
                k1 = mid + 1 - j_lo
                for met in ("fpr", "alarm"):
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
            if kind in ("exact", "cusum"):
                chk.exact("records: pooled cells empty for exact equality and CUSUM", pool, np.zeros_like(pool),
                          f"{cx.tag} {rn} {ro}")
            else:
                chk.exact("records: pooled cells hold every evaluation value", pool.sum(axis=-1),
                          np.full(T, nE * N * K), f"{cx.tag} {rn} {ro}")
                chk.exact("R2: pooled cells exact at the threshold", pool[:, mid + 1:].sum(axis=-1),
                          exact["fpr"].sum(axis=0).astype(np.int64), f"{cx.tag} {rn} {ro}")
            if kind == "cusum":
                ph = Z[pre + "pool_h"].astype(np.float64)
                chk.exact("records: pooled CUSUM counts at h on the matched grid equal the exact counts",
                          ph[:, m_one], exact["fpr"].sum(axis=0), f"{cx.tag} {rn} {ro}")
            for n in e83.window_n:
                wh = Z[pre + f"whist{n}"].astype(np.int64)
                chk.exact("records: window-count histograms cover every window and every alarm",
                          np.stack([wh.sum(axis=-1), (wh * np.arange(wh.shape[-1])).sum(axis=-1)]),
                          np.stack([np.full(T, nE * K * (N // n)), exact["fpr"].sum(axis=0).astype(np.int64)]),
                          f"{cx.tag} {rn} {ro} n={n}")
            # matched factors and window rules, then fpr.csv
            s1, s2 = Z[pre + "s1"], Z[pre + "s2"]
            for ti in range(T):
                if kind == "exact":
                    mf = None
                elif kind == "cusum":
                    mf = h_from_counts(Z[pre + "pool_h"][ti], FPR0 * nE * N * K, lhm, loglog=True)
                else:
                    q = quantile_from_hist(pool[ti].astype(np.float64), log_e, 1.0 - FPR0)
                    mf = q if 0.25 < q < 4.0 else None
                cx.mf[(rn, ro, ti)] = mf
                for n in e83.window_n:
                    cx.kst[(rn, ro, ti, n)] = kstar_of(Z[pre + f"whist{n}"][ti], e83.window_alpha)
            for ti, t in enumerate(P.t_grid):
                r = tabs.fpr.get((cx.sig, cx.first, rn, ro, tkey(t)))
                if r is None:
                    continue
                where = f"{cx.tag} {rn} {ro} t={t:g}"
                chk.flag("fpr.csv: labels (encoding, m, c, kind, n_cal, n_eval, interval, cusum_k)",
                         r["encoding"] == ENC and int(r["m"]) == M_ and int(r["c"]) == C_ and r["kind"] == kind
                         and int(r["n_cal"]) == nC and int(r["n_eval"]) == nE
                         and r["interval"] == ("eval_only" if rn in EVAL_ONLY else "two_stage")
                         and (r["cusum_k"] == "" if kind != "cusum" else
                              fnum(r["cusum_k"]) == (e83.cusum_k if CUSUM_K[rn] == "k" else e83.cusum_k_large)), where)
                chk.rel("fpr.csv: threshold of every rule (FS / 2^b, theta, theta0 rho, k_C rho, theta_p rho_p, k, h)",
                        thr_t[ti], fnum(r["threshold"]), TOL_H if kind == "cusum" else TOL_K, where)
                if kind == "cusum":
                    sf = 1.0 if rn == "cusum_t0" else (cx.laws["rho"][ro][ti] if rn == "cusum_band"
                                                         else cx.laws["rhop"][ro][ti])
                    chk.rel("fpr.csv: CUSUM scale factor (1, rho, rho_p)", sf, fnum(r["scale_factor"]), TOL_REC, where)
                for met in ("fpr", "alarm"):
                    k_ = (rn, ro, met)
                    chk.rel("fpr.csv: point estimates (exact counts over the evaluation ensemble)", cx.est[k_][ti],
                            fnum(r[met]), TOL_REC, where)
                    jks = [cx.jke[k_][:, ti]] if cx.jkc[k_] is None else [cx.jkc[k_][:, ti], cx.jke[k_][:, ti]]
                    compare_bca(chk, "fpr.csv: BCa intervals (two_stage: both jackknives; eval_only: evaluation)",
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
                for n in e83.window_n:
                    ks, gam, sh_ = cx.kst[(rn, ro, ti, n)]
                    chk.exact("fpr.csv: k*(n) from the stored window-count histograms", np.array(ks),
                              np.array(int(r[f"kstar_{n}"])), f"{where} n={n}")
                    chk.rel("fpr.csv: gamma(n) and share(>= k*) of the randomized count rule", [gam, sh_],
                            [fnum(r[f"gamma_{n}"]), fnum(r[f"window_share_at_kstar_{n}"])], TOL_REC, f"{where} n={n}")
    # contrasts.csv: every rule against the band of the same readout
    for rn, kind in P.rules:
        if rn == "band":
            continue
        for ro in READOUTS:
            for met in ("fpr", "alarm"):
                A, Bk = (rn, ro, met), ("band", ro, met)
                for ti, t in enumerate(P.t_grid):
                    r = tabs.con.get((cx.sig, cx.first, ro, rn, met, tkey(t)))
                    if r is None:
                        continue
                    where = f"{cx.tag} {rn} {ro} {met} t={t:g}"
                    d = float(cx.est[A][ti] - cx.est[Bk][ti])
                    bd = cx.boot[A][:, ti] - cx.boot[Bk][:, ti]
                    jca = cx.est[A][ti] if cx.jkc[A] is None else cx.jkc[A][:, ti]
                    jks = [jca - cx.jkc[Bk][:, ti], cx.jke[A][:, ti] - cx.jke[Bk][:, ti]]
                    chk.flag("contrasts.csv: base and interval labels (two_stage, eval_only_for_<rule>)",
                             r["base"] == "band" and r["interval"] == ("two_stage" if rn not in EVAL_ONLY
                                                                        else f"eval_only_for_{rn}"), where)
                    chk.scaled("contrasts.csv: a, b and the difference", [cx.est[A][ti], cx.est[Bk][ti], d],
                               [fnum(r["a"]), fnum(r["b"]), fnum(r["diff"])], TOL_REC, where, scale=1.0)
                    compare_bca(chk, "contrasts.csv: BCa intervals of the paired differences", bd, d, jks, lev,
                                fnum(r["diff_lo"]), fnum(r["diff_hi"]), fnum(r["p_bca"]), ties, where,
                                name_p="contrasts.csv: p values (E11's bca_p)")
    say(f"# {cx.tag}: records checked (weights, factors, cells, replicates, fpr.csv, contrasts.csv, calibration.csv)")


# ----------------------------------------------------------------------------------------
# evaluation arrays rebuilt from the seeds
# ----------------------------------------------------------------------------------------
def fault_positions(P, cx):
    """Trial positions of every device fault: SeedSequence([seed_base, 86, configuration index])."""
    e83 = P.e83
    g = np.random.default_rng(np.random.SeedSequence([e83.seed_base, e83.branch_fault, cx.ci]))
    n, nE = int(e83.n_trials), cx.n_eval
    out = {}
    for fname, kind, d in P.faults:
        if kind not in DEVICE_FAULT_KINDS:
            continue
        aa = g.integers(0, nE, n)
        rr = g.integers(0, 128, n)
        cc = g.integers(0, P.K if kind == "checksum_offset" else 128, n)
        br = g.integers(0, 2, n)
        sg = np.where(g.integers(0, 2, n) == 0, 1.0, -1.0)
        out[fname] = (aa, rr, cc, br, sg)
    return out


def eval_arrays(chk, P, cfg, e3, cx, n_sub):
    e83, e31 = P.e83, P.e31
    arrs = []
    ones = np.ones((1, cfg.R))
    for i in range(n_sub):
        a = cx.first + i
        st, lay, X = build_array(ENC, cx.sig, M_, C_, a, e31.branch_eval_device, e31.branch_eval_inputs, cfg, e3, P.N)
        M0, _ = encodings.effective_matrix(st, lay, 1.0, False, cfg)
        X0 = np.random.default_rng(np.random.SeedSequence(
            [e83.seed_base, e83.branch_stream_eval, a, cx.si])).random((e83.n_stream0, cfg.R))
        r00 = checksum.residuals(X0 @ M0, lay).astype(np.float32).astype(np.float64)
        arrs.append(dict(st=st, lay=lay, X=X, xbar=X.mean(axis=1), qg=np.sqrt((r00 * r00).mean(axis=0)),
                         P0=checksum.residuals(ones @ M0, lay).astype(np.float32).astype(np.float64)[0]))
    chk.rel("evaluation: q_g of the evaluation arrays (separate t0 stream, branch 84)",
            np.stack([x["qg"] for x in arrs]), cx.Z["q_group_eval"][:n_sub], TOL_REC, cx.tag)
    chk.rel("evaluation: P0 of the evaluation arrays (probe residual at t0, float32)",
            np.stack([x["P0"] for x in arrs]), cx.Z["probe_t0_eval"][:n_sub], TOL_REC, cx.tag)
    return arrs


def data_at(arrs, t, cfg):
    C, K = 128, 128 // M_
    ones = np.ones((1, cfg.R))
    keys = ("r", "P", "s", "yck", "y0", "Pck", "P0col")
    D = {k: [] for k in keys}
    for x in arrs:
        M, _ = encodings.effective_matrix(x["st"], x["lay"], float(t), False, cfg)
        Y = x["X"] @ M
        Pf = ones @ M
        D["r"].append(checksum.residuals(Y, x["lay"]).astype(np.float32).astype(np.float64))
        D["P"].append(checksum.residuals(Pf, x["lay"]).astype(np.float32).astype(np.float64)[0])
        D["s"].append(encodings._ratio_scale(x["st"], float(t), True))
        D["yck"].append(Y[:, C:C + K].astype(np.float32).astype(np.float64))
        D["y0"].append(Y[:, 0].astype(np.float32).astype(np.float64))
        D["Pck"].append(float(np.float32(Pf[0, C])))
        D["P0col"].append(float(np.float32(Pf[0, 0])))
    D = {k: np.asarray(v) for k, v in D.items()}
    D["xbar"] = np.stack([x["xbar"] for x in arrs])
    D["qg"] = np.stack([x["qg"] for x in arrs])
    D["P0"] = np.stack([x["P0"] for x in arrs])
    return D


def ewma_from(x, v0, shift):
    """One pass of the EWMA over x (..., N) from the state v0 (...,): the state before every sample."""
    alpha = 2.0 ** (-shift)
    out = np.empty_like(x)
    v = np.array(v0, dtype=float, copy=True)
    for n in range(x.shape[-1]):
        out[..., n] = v
        v = v + alpha * (x[..., n] - v)
    return out


def healthy_rules(P, cx, D, ro, ti):
    """Alarms, signed statistics and cell statistics of every rule on the rebuilt arrays at (t, readout)."""
    th, lw = cx.th, cx.laws
    e83 = P.e83
    sc = D["s"][:, None, None] if ro == "ratio" else 1.0
    z = sc * D["r"]
    xbar = D["xbar"][:, :, None]
    rho, rhop = lw["rho"][ro][ti], lw["rhop"][ro][ti]
    out = {}
    for rn, kind in P.rules:
        thr = cx.thr[(rn, ro)][ti]
        o = {}
        if kind == "exact":
            qb = thr
            y1 = sc * D["yck"]
            o["al"] = np.round(y1 / qb) != np.round((y1 - z) / qb)
            o["sg"] = z / qb
        elif kind in ("const", "band"):
            st = np.abs(z)
            o.update(al=st > thr, sg=z / thr, cell=(st, thr))
        elif kind == "band_g":
            st = np.abs(z) / D["qg"][:, None, :]
            o.update(al=st > thr, sg=(z / D["qg"][:, None, :]) / thr, cell=(st, thr))
        elif kind == "band_g_add":
            q = D["qg"][:, None, :]
            tg = np.sqrt(th["kC"] ** 2 + (th["theta0"] / q) ** 2 * (rho ** 2 - 1))
            st = np.abs(z) / q
            o.update(al=st > tg, sg=(z / q) / tg, cell=(st / tg, 1.0), tg=tg[:, 0, :])
        elif kind == "probe":
            zp = sc * (D["r"] - xbar * D["P"][:, None, :])
            st = np.abs(zp)
            o.update(al=st > thr, sg=zp / thr, cell=(st, thr))
        elif kind == "ewma":
            sh = int(rn[6:])
            z2 = z * z
            if rn.startswith("ewma_g"):
                v = ewma_prev(np.transpose(z2, (0, 2, 1)), sh, int(e83.ewma_passes))     # (S, K, N)
                u = z / np.sqrt(np.transpose(v, (0, 2, 1)))
            else:
                v = ewma_prev(z2.mean(axis=2), sh, int(e83.ewma_passes))                 # (S, N)
                u = z / np.sqrt(v[:, :, None])
            st = np.abs(u)
            o.update(al=st > thr, sg=u / thr, cell=(st, thr), v=v)
        elif kind == "cusum":
            sp0 = lw["sp0"][ro]
            if rn in ("cusum_t0", "cusum_band"):
                x = (z - xbar * D["P0"][:, None, :]) / sp0
                if rn == "cusum_band":
                    x = x / rho
            else:
                x = sc * (D["r"] - xbar * D["P"][:, None, :]) / (sp0 * rhop)
            o.update(x=x, sg=x)
        out[rn] = o
    return out


def window_hist(al, n):
    S, N, K = al.shape
    w = al.reshape(S, N // n, n, K).sum(axis=2)
    return np.bincount(w.ravel(), minlength=n + 1)


def check_eval_t(chk, P, cx, D, ro, ti, n_sub, acc):
    """Statistics of every rule at (t, readout) against the records; returns the healthy streams."""
    Z = cx.Z
    e83, e31 = P.e83, P.e31
    edges = edges_of(e31)
    lf = np.log(Z["h_factors"])
    t = P.t_grid[ti]
    H = healthy_rules(P, cx, D, ro, ti)
    r2n = min(int(e83.r2_arrays), n_sub)
    for rn, kind in P.rules:
        pre = f"{rn}__{ro}__"
        where = f"{cx.tag} {rn} {ro} t={t:g}"
        o = H[rn]
        mf = cx.mf.get((rn, ro, ti))
        if kind == "cusum":
            kk = CUSUM_K[rn]
            h = cx.th["h"][kk]
            kv = float(e83.cusum_k if kk == "k" else e83.cusum_k_large)
            hb = Z[f"h_boot_{kk}"]
            hl = [h] + list(h * Z["h_factors"]) + list(h * Z["h_matched_factors"]) + [hb.min(), hb.max()]
            if mf is not None:
                hl.append(h * mf)
            xt = np.ascontiguousarray(np.transpose(o["x"], (1, 0, 2)))
            keep = (0, len(hl) - 1) if mf is not None else (0,)
            cnt, anyc, seqs = cusum_run(xt, kv, np.array(hl)[:, None, None], keep=keep)
            nh, nm_ = len(Z["h_factors"]), len(Z["h_matched_factors"])
            o["al"] = np.transpose(seqs[0], (1, 0, 2))
            if mf is not None:
                o["alm"] = np.transpose(seqs[len(hl) - 1], (1, 0, 2))
            chk.exact("evaluation: CUSUM counts on the h grid per array, group-summed (hcnt, hany)",
                      np.stack([cnt[1:1 + nh].sum(axis=-1).T, anyc[1:1 + nh].T]),
                      np.stack([cx.sub(pre + "hcnt", n_sub)[:, ti], cx.sub(pre + "hany", n_sub)[:, ti]]).astype(np.int64), where)
            acc.setdefault((rn, ro, "pool_h"), np.zeros((P.T, nm_), np.int64))[ti] += \
                cnt[1 + nh:1 + nh + nm_].sum(axis=(1, 2))
            if r2n:
                i0 = 1 + nh + nm_
                direct = cnt[i0:i0 + 2, :r2n].sum(axis=(1, 2)).astype(float)
                ip = interp_grid(cx.sub(pre + "hcnt", n_sub)[:r2n, ti].astype(float), lf, np.array([hb.min(), hb.max()]) / h).sum(axis=0)
                acc["r2"] = max(acc.get("r2", 0.0), float(np.max(np.abs(ip - direct) / np.maximum(direct, 1.0))))
        al = o["al"]
        chk.exact("evaluation: exceedances per array, group and t of every rule and readout (cnt)", al.sum(axis=1),
                  cx.sub(pre + "cnt", n_sub)[:, ti], where)
        chk.exact("evaluation: alarmed inferences per array and t of every rule and readout (any)",
                  al.any(axis=2).sum(axis=1), cx.sub(pre + "any", n_sub)[:, ti], where)
        sgv = o["sg"]
        r1, r2 = cx.sub(pre + "s1", n_sub)[:, ti], cx.sub(pre + "s2", n_sub)[:, ti]
        chk.scaled("evaluation: sums of the signed statistic over its threshold (s1)", sgv.sum(axis=1), r1, TOL_SUM,
                   where, scale=max(float(np.sqrt(np.abs(r2).max() * P.N)), 1e-300))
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
                if kind == "band_g_add":
                    o["alm"] = st > mf
                else:
                    o["alm"] = st > mf * thr
        for n in e83.window_n:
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
def window_power(al, n, ks, gam):
    """Randomized window power of every stream: mean over its windows of 1 (count >= k*), gamma
    (count = k* - 1), 0 otherwise."""
    w = al.reshape(al.shape[0], al.shape[1] // n, n).sum(axis=-1)
    return np.where(w >= ks, 1.0, np.where(w == ks - 1, gam, 0.0)).mean(axis=-1)


def trial_metrics(al, ks10, ks100, N):
    first = np.where(al.any(axis=-1), np.argmax(al, axis=-1), N)
    return al.mean(axis=-1), first, window_power(al, 10, *ks10), window_power(al, 100, *ks100)


def check_faults_t(chk, P, cx, D, arrs, H, ro, ti, pos, n_sub, cfg, fstat):
    Z = cx.Z
    e83 = P.e83
    N = P.N
    t = P.t_grid[ti]
    L = math.log(t)
    lam = arrs[0]["lay"].lam
    th, lw = cx.th, cx.laws
    rho, rhop, sp0 = lw["rho"][ro][ti], lw["rhop"][ro][ti], lw["sp0"][ro]
    scv = D["s"] if ro == "ratio" else np.ones(len(arrs))
    zall = (D["s"][:, None, None] if ro == "ratio" else 1.0) * D["r"]
    for fname, kind, d in P.faults:
        if kind == "column":
            aa = np.arange(cx.n_eval)
        else:
            aa, rr, cc, br, sg = pos[fname]
        sel = np.flatnonzero(aa < n_sub)
        if sel.size == 0:
            continue
        a = aa[sel]
        n = sel.size
        X = [arrs[i]["X"] for i in a]
        small = floored = None
        if kind == "column":
            k = np.zeros(n, int)
            if fname == "checksum_column_open":
                dr = -D["yck"][a, :, 0]
                dP = -D["Pck"][a]
            else:
                dr = lam * D["y0"][a]
                dP = lam * D["P0col"][a]
        else:
            i_r, j_c, b_r, s_g = rr[sel], cc[sel], br[sel], sg[sel]
            bs = np.where(b_r == 0, 1.0, -1.0)
            xi = np.stack([X[q][:, i_r[q]] for q in range(n)])
            if kind == "checksum_offset":
                k = j_c
                e = bs * s_g * d
                dr = xi * e[:, None]
                dP = e
            elif kind == "data_offset":
                k = j_c // M_
                e = bs * s_g * d
                dr = -lam * xi * e[:, None]
                dP = -lam * e
            else:
                k = j_c // M_
                e = np.empty(n)
                small = np.empty(n)
                floored = np.empty(n)
                for q in range(n):
                    st, lay = arrs[a[q]]["st"], arrs[a[q]]["lay"]
                    pc = lay.pos_cols[j_c[q]] if b_r[q] == 0 else lay.neg_cols[j_c[q]]
                    g0, nu = st.g0[i_r[q], pc], st.nu[i_r[q], pc]
                    gn = max(g0 + s_g[q] * d, cfg.g0_floor)
                    e[q] = bs[q] * (gn - g0) * np.exp(-nu * L)
                    small[q] = float(abs(gn - g0) < 0.05)
                    floored[q] = float(g0 + s_g[q] * d < cfg.g0_floor)
                dr = -lam * xi * e[:, None]
                dP = -lam * e
        rh = D["r"][a, :, k]
        rf = rh + dr
        scs = scv[a][:, None]
        zf = scs * rf
        zh = zall[a, :, k]
        Ph = D["P"][a, k]
        Pf = Ph + dP
        xb = D["xbar"][a]
        if fname == "checksum_column_open":
            yf = np.zeros_like(rf)
        elif kind == "checksum_offset":
            yf = D["yck"][a, :, k] + dr
        else:
            yf = D["yck"][a, :, k]
        res = {}
        for rn, kind_r in P.rules:
            thr = cx.thr[(rn, ro)][ti]
            mf = cx.mf.get((rn, ro, ti))
            hh = H[rn]
            alh = hh["al"][a, :, k]
            alhm = hh["alm"][a, :, k] if "alm" in hh else None
            if kind_r == "exact":
                y1 = scs * yf
                res[(rn, "static")] = (np.round(y1 / thr) != np.round((y1 - zf) / thr), None, alh, None)
            elif kind_r in ("const", "band"):
                stf = np.abs(zf)
                res[(rn, "static")] = (stf > thr, (stf > mf * thr) if mf is not None else None, alh, alhm)
            elif kind_r == "band_g":
                stf = np.abs(zf) / D["qg"][a, k][:, None]
                res[(rn, "static")] = (stf > thr, (stf > mf * thr) if mf is not None else None, alh, alhm)
            elif kind_r == "band_g_add":
                q = D["qg"][a, k][:, None]
                tg = np.sqrt(th["kC"] ** 2 + (th["theta0"] / q) ** 2 * (rho ** 2 - 1))
                stf = np.abs(zf) / q
                res[(rn, "static")] = (stf > tg, (stf / tg > mf) if mf is not None else None, alh, alhm)
            elif kind_r == "probe":
                for state, Pv in (("onset", Ph), ("steady", Pf)):
                    stf = np.abs(scs * (rf - xb * Pv[:, None]))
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
                for state, v in (("onset", ewma_from(xin, v0, sh)), ("steady", ewma_prev(xin, sh, int(e83.ewma_passes)))):
                    stf = np.abs(zf) / np.sqrt(v)
                    res[(rn, state)] = (stf > thr, (stf > mf * thr) if mf is not None else None, alh, alhm)
        # CUSUM rules, every state in one run: thresholds h and h times the matched factor
        runs = []
        for rn, kind_r in P.rules:
            if kind_r != "cusum":
                continue
            for state in STATES[rn]:
                if rn in ("cusum_t0", "cusum_band"):
                    x = (zf - xb * D["P0"][a, k][:, None]) / sp0
                    if rn == "cusum_band":
                        x = x / rho
                else:
                    Pv = Ph if state == "onset" else Pf
                    x = scs * (rf - xb * Pv[:, None]) / (sp0 * rhop)
                runs.append((rn, state, x))
        xs = np.ascontiguousarray(np.transpose(np.stack([x for _, _, x in runs]), (2, 0, 1)))     # (N, runs, n)
        kv = np.array([e83.cusum_k if CUSUM_K[rn] == "k" else e83.cusum_k_large for rn, _, _ in runs])[None, :, None]
        hv = np.array([[th["h"][CUSUM_K[rn]] for rn, _, _ in runs],
                       [th["h"][CUSUM_K[rn]] * cx.mf[(rn, ro, ti)] if cx.mf.get((rn, ro, ti)) is not None else np.inf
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
            chk.exact("faults: trial arrays (positions regenerated, SeedSequence([seed_base, 86, configuration index]))",
                      a, Z[pre + "arr"][sel], where)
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
            if small is not None:
                chk.rel("faults: small and floored device changes per trial (|g_new - g0| < 0.05, floor applied)",
                        np.stack([small, floored]), np.stack([Z[pre + "small"][sel], Z[pre + "floored"][sel]]), 0.0,
                        where)
            fstat["rows"] += 1
        fstat["trials"] += n


# ----------------------------------------------------------------------------------------
# detection records: detection.csv and det_contrasts.csv
# ----------------------------------------------------------------------------------------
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


def check_detection_records(chk, P, cx, tabs, ties, pos, say):
    Z = cx.Z
    e83 = P.e83
    lev = P.e31.ci_level
    we = cx.we
    out = {}
    for fname, kind, d in P.faults:
        arr_ref = np.arange(cx.n_eval) if kind == "column" else pos[fname][0]
        for ro in READOUTS:
            for ti in P.fault_ti:
                t = P.t_grid[ti]
                keys, cols = [], []
                for rn, kind_r in P.rules:
                    for state in STATES[rn]:
                        pre = f"det__{fname}__{ro}__{rn}__{state}__{t:g}__"
                        where = f"{cx.tag} {fname} {ro} {rn} {state} t={t:g}"
                        r = tabs.det.get((cx.sig, cx.first, fname, ro, rn, state, tkey(t)))
                        chk.flag("detection: per-trial records and a detection.csv row for every fault, rule, "
                                 "state, readout and t", pre + "pf" in cx.keys and r is not None, where)
                        if pre + "pf" not in cx.keys:
                            continue
                        arr = Z[pre + "arr"].astype(np.int64)
                        chk.exact("detection: trial arrays of every rule equal the regenerated positions", arr, arr_ref,
                                  where)
                        pf, ph = Z[pre + "pf"], Z[pre + "ph"]
                        ff, fh = Z[pre + "ff"], Z[pre + "fh"]
                        val = {"n_trials": float(len(pf)), "detection": pf.mean(), "fpr_pair": ph.mean(),
                               "excess": pf.mean() - ph.mean()}
                        for n in e83.latency_n:
                            lat = state in ("static", "onset")
                            val[f"first_within_{n}"] = float(np.mean(ff < n)) if lat else math.nan
                            val[f"first_within_{n}_fault_free"] = float(np.mean(fh < n)) if lat else math.nan
                        for n in e83.window_n:
                            ks, gam = cx.kst[(rn, ro, ti, n)][:2]
                            val.update({f"window_power_{n}": Z[pre + f"wf{n}"].mean(),
                                        f"window_fpr_pair_{n}": Z[pre + f"wh{n}"].mean(),
                                        f"kstar_{n}": float(ks), f"gamma_{n}": gam})
                        has_m = pre + "pmf" in cx.keys
                        val["detection_matched"] = Z[pre + "pmf"].mean() if has_m else math.nan
                        val["fpr_pair_matched"] = Z[pre + "pmh"].mean() if has_m else math.nan
                        dev = kind == "device"
                        val["share_change_below_0.05"] = Z[pre + "small"].mean() if dev else math.nan
                        val["share_floored"] = Z[pre + "floored"].mean() if dev else math.nan
                        if r is not None:
                            chk.flag("detection.csv: trial count and interval label (eval_only_thresholds_fixed)",
                                     len(pf) == (e83.n_trials if kind != "column" else cx.n_eval)
                                     and r["interval"] == "eval_only_thresholds_fixed", where)
                            chk.flag("detection.csv: no matched rate for exact equality",
                                     kind_r != "exact" or (not has_m and r["detection_matched"] == ""), where)
                            chk.scaled("detection.csv: every column from the per-trial records (rates, latencies, "
                                       "randomized window power, k*, gamma, matched, small and floored shares)",
                                       [val[k_] for k_ in val], [fnum(r.get(k_)) for k_ in val], TOL_REC, where,
                                       scale=1.0)
                        keys.append((rn, state))
                        cols.append(np.stack([pf, pf - ph, Z[pre + "wf10"], Z[pre + "wf100"]], axis=1))
                if not keys:
                    continue
                X = np.concatenate(cols, axis=1)
                ib = keys.index(("band", "static"))
                # the excess minus the band's in alarm counts (integers), scaled back by 1/N
                cnt_x = [np.rint(X[:, 4 * i] * P.N) - np.rint((X[:, 4 * i] - X[:, 4 * i + 1]) * P.N)
                         for i in range(len(keys))]
                emb = np.stack([cnt_x[i] - cnt_x[ib] for i in range(len(keys))], axis=1)
                XA = np.concatenate([X, emb], axis=1)
                est, R, J = replicate_means(XA, arr_ref, cx.n_eval, we)
                J2 = replicate_means(XA, arr_ref, cx.n_eval, we, drop_empty=True)[2]
                nq = 4 * len(keys)
                est, R, J, J2 = est.copy(), R.copy(), J.copy(), J2.copy()
                est[nq:] /= P.N
                R[:, nq:] /= P.N
                J[:, nq:] /= P.N
                J2[:, nq:] /= P.N
                lo_hi = np.percentile(R[:, :nq], [100 * (1 - lev) / 2, 100 * (1 + lev) / 2], axis=0)
                for i, (rn, state) in enumerate(keys):
                    r = tabs.dco.get((cx.sig, cx.first, fname, ro, rn, state, tkey(t)))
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
                    chk.scaled("det_contrasts.csv: paired excess minus the band's (same trials)", est[c],
                               fnum(r["excess_minus_band"]), TOL_REC, where, scale=1.0)
                    args_ = (fnum(r["excess_minus_band_lo"]), fnum(r["excess_minus_band_hi"]), fnum(r["p_bca"]))
                    sub = Checker()
                    compare_bca(sub, "x", R[:, c], est[c], [J[:, c]], lev, *args_, TieStats(), where)
                    jj = J
                    if any(it["bad"] for it in sub.items.values()) and len(J2) < len(J):
                        sub2 = Checker()
                        compare_bca(sub2, "x", R[:, c], est[c], [J2[:, c]], lev, *args_, TieStats(), where)
                        if not any(it["bad"] for it in sub2.items.values()):
                            jj = J2
                            ties.jk_empty += 1
                    compare_bca(chk, "det_contrasts.csv: BCa intervals of the excess minus the band's (evaluation "
                                "jackknife)", R[:, c], est[c], [jj[:, c]], lev, *args_, ties, where,
                                name_p="det_contrasts.csv: p values of the excess minus the band's")
                if fname == "data_offset_0.3" and ti == 0:
                    out[(fname, ro, ti)] = (keys, X, arr_ref)
    say(f"# {cx.tag}: detection records checked")
    return out


# ----------------------------------------------------------------------------------------
# primary claims
# ----------------------------------------------------------------------------------------
def check_primary(chk, P, tabs, prim, ties):
    rows = tabs.raw["primary"]
    chk.flag("primary.csv: all seven claims present with finite values",
             len(rows) == 7 and all(np.isfinite([fnum(r[k_]) for k_ in ("diff", "diff_lo", "diff_hi", "p_bca", "p_holm")]).all()
                                    for r in rows))
    if prim is None or len(rows) != 7:
        chk.flag("primary.csv: the seven claims recomputed", False, "primary configuration or rows missing")
        return {}
    cx, det = prim["cx"], prim["det"]
    if ("data_offset_0.3", "ratio", 0) not in det or ("data_offset_0.3", "direct", 0) not in det:
        chk.flag("primary.csv: the seven claims recomputed", False, "records of data_offset_0.3 at t0 missing")
        return {}
    lev = P.e31.ci_level
    t0, t_last = P.t_grid[0], P.t_grid[-1]
    mine = {}
    # P1: randomized window power at n = 10, cusum_probe (onset) minus probe (onset), data_offset_0.3 at t0
    xs = {}
    for ro in READOUTS:
        keys, X, arr = det[("data_offset_0.3", ro, 0)]
        i1, i2 = keys.index(("cusum_probe", "onset")), keys.index(("probe", "onset"))
        xs[ro] = (X[:, 4 * i1 + 2] - X[:, 4 * i2 + 2], arr)
    chk.flag("primary: P1 per trial equal for both readouts at t0", np.array_equal(xs["ratio"][0], xs["direct"][0]))
    x, arr = xs["direct"]
    e, Rr, Jj = replicate_means(x[:, None], arr, cx.n_eval, cx.we, drop_empty=True)      # arrays holding trials, as in det_contrasts.csv
    mine["P1", "both"] = (e[0], Rr[:, 0], [Jj[:, 0]], "eval_only_thresholds_fixed",
                          "cusum_probe (onset) minus probe (onset)", "window power at n = 10, data_offset_0.3", t0)
    for ro in READOUTS:
        for claim, rn in PRIMARY_RULE.items():
            A, Bk = (rn, ro, "fpr"), ("band", ro, "fpr")
            d = float(cx.est[A][-1] - cx.est[Bk][-1])
            bd = cx.boot[A][:, -1] - cx.boot[Bk][:, -1]
            jca = cx.est[A][-1] if cx.jkc[A] is None else cx.jkc[A][:, -1]
            jks = [jca - cx.jkc[Bk][:, -1], cx.jke[A][:, -1] - cx.jke[Bk][:, -1]]
            lab = f"eval_only_for_{rn}" if rn in EVAL_ONLY else "two_stage"
            mine[claim, ro] = (d, bd, jks, lab, f"{rn} minus band", "false-alarm rate", t_last)
            cr = tabs.con.get((cx.sig, cx.first, ro, rn, "fpr", tkey(t_last)))
            r = rows[PRIMARY.index((claim, ro))]
            chk.flag("primary.csv: P2 to P4 equal their contrasts.csv rows (difference, interval, p, label)",
                     cr is not None and all(cr[a] == r[b] for a, b in (("diff", "diff"), ("diff_lo", "diff_lo"),
                                                                     ("diff_hi", "diff_hi"), ("p_bca", "p_bca"),
                                                                     ("interval", "interval"))), f"{claim} {ro}")
    ps = []
    for r, (claim, ro) in zip(rows, PRIMARY):
        where = f"{claim} {ro}"
        e, b, jks, lab, rule, qty, t = mine[(claim, ro)]
        chk.flag("primary.csv: labels (claim, readout, rule, quantity, t, interval)",
                 r["claim"] == claim and r["rule"] == rule and r["quantity"] == qty and float(r["t_rel"]) == t
                 and r["interval"] == lab and (r["readout"] == "both (equal at t0)" if claim == "P1" else r["readout"] == ro),
                 where)
        chk.scaled("primary.csv: differences (P1 from the per-trial records, P2 to P4 from the rates)", e,
                   fnum(r["diff"]), TOL_REC, where, scale=1.0)
        compare_bca(chk, "primary.csv: BCa intervals of the seven claims", b, e, jks, lev, fnum(r["diff_lo"]),
                    fnum(r["diff_hi"]), fnum(r["p_bca"]), ties, where, name_p="primary.csv: p values (bca_p)")
        ps.append(fnum(r["p_bca"]))
    chk.rel("primary.csv: Holm over the seven claims (of the reproduced p values)", holm(ps),
            [fnum(r["p_holm"]) for r in rows], TOL_REC)
    pdet = prim.get("pdet", {})
    v = pdet.get("P1|direct")
    chk.scaled("primary: P1 of the partial file (difference, interval, p)", [mine["P1", "both"][0]] if v else [math.nan],
               [v[0]] if v else [0.0], TOL_REC, scale=1.0)
    if v:
        r = rows[0]
        chk.flag("primary: P1 of the partial file equals primary.csv", [str(x) for x in v] ==
                 [r["diff"], r["diff_lo"], r["diff_hi"], r["p_bca"]])
    return {(c, ro): (fnum(r["diff"]), fnum(r["diff_lo"]), fnum(r["diff_hi"]), fnum(r["p_bca"]), fnum(r["p_holm"]))
            for r, (c, ro) in zip(rows, PRIMARY)}


# ----------------------------------------------------------------------------------------
# run log
# ----------------------------------------------------------------------------------------
def find_log(run, stamp):
    out_root = run.resolve().parent
    root = out_root.parent.parent if out_root.parent.name.lower() == "results" else out_root.parent
    return root / "logs" / "E8.3" / f"E8.3_{stamp}.log"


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


def check_log(chk, P, tabs, log_path, prim_vals, cal_vals, own):
    if not log_path.exists():
        chk.note("(note) run log", f"{relpath(log_path)} not found; the log lines are not compared")
        return
    chk.note("(note) run log", relpath(log_path))
    lines = [ln.split(" INFO ", 1)[1] if " INFO " in ln else ln
             for ln in log_path.read_text(encoding="utf-8").splitlines()]
    t_last = tkey(P.t_grid[-1])
    # budget lines
    seen = set()
    rx = re.compile(r"^budget criterion, (\S+) / (\S+) \(largest upper bound over t <= ([\d.]+), (\S+)\): (.*?); "
                    r"rate at the last time point (.*)$")
    for ln in lines:
        m = rx.match(ln)
        if not m:
            continue
        rn, ro, bud, lab, lst, rates = m.groups()
        seen.add((rn, ro))
        ok = [conf_label(s, f) for s, f in P.confs
              if max(fnum(tabs.fpr[(s, f, rn, ro, tkey(t))]["fpr_hi"]) for t in P.t_grid) <= P.e31.fpr_budget_ucb]
        chk.flag("log: budget criterion lines (configurations within budget, interval label)",
                 float(bud) == P.e31.fpr_budget_ucb and lab == ("eval_only" if rn in EVAL_ONLY else "two_stage")
                 and ((lst == "none" and not ok) or lst == ", ".join(ok)), f"{rn} {ro}: {lst} vs {ok}")
        got = dict(x.split(": ") for x in rates.split(", "))
        good = set(got) == {conf_label(s, f) for s, f in P.confs} and all(
            num_close(got[conf_label(s, f)], fnum(tabs.fpr[(s, f, rn, ro, t_last)]["fpr"])) for s, f in P.confs)
        chk.flag("log: budget lines, rate at the last time point (four decimals)", good, f"{rn} {ro}")
    chk.flag("log: a budget line for every rule and readout", seen == {(r[0], ro) for r in P.rules for ro in READOUTS})
    # primary lines
    rx = re.compile(r"^primary claim (P\d), (.+?), (.+?), t/t0 (\S+): (.+) ([+-]\d+\.\d+) \[([+-]\d+\.\d+), "
                    r"([+-]\d+\.\d+)\], p (\d+\.\d+), Holm (\d+\.\d+) \((\S+)\)$")
    n_p = 0
    for ln in lines:
        m = rx.match(ln)
        if not m:
            continue
        claim, ro = m.group(1), m.group(2).split(" ")[0]
        v = prim_vals.get((claim, ro))
        n_p += 1
        ok = v is not None and all(num_close(s, x) for s, x in zip(m.groups()[5:10], v))
        chk.flag("log: primary claim lines (difference, interval, p, Holm)", ok, f"{claim} {ro}")
    chk.flag("log: seven primary claim lines", n_p == 7)
    pl = [ln for ln in lines if ln.startswith("primary claims: ")]
    chk.flag("log: 'primary claims: 7 of 7 present with finite values: PASS'",
             len(pl) == 1 and pl[0].startswith("primary claims: 7 of 7 present") and pl[0].endswith("PASS"),
             pl[0] if pl else "missing")
    # calibration lines
    rx = re.compile(r"^config (\S+): theta0 (\S+), theta_probe (\S+), k_C (\S+), ewma k \{(.*)\}, h \{(.*)\}, "
                    r"theta\(t\) ratio \[(.*)\], direct \[(.*)\], FS (\S+)$")
    n_c = 0
    for ln in lines:
        m = rx.match(ln)
        if not m or m.group(1) not in cal_vals:
            continue
        n_c += 1
        th = cal_vals[m.group(1)]
        ok = num_close(m.group(2), th["theta0"]) and num_close(m.group(3), th["thp"]) and num_close(m.group(4), th["kC"])
        ek = dict((a.strip().strip("'"), b) for a, b in (x.split(":") for x in m.group(5).split(",")))
        ok &= all(num_close(ek.get(k_), th["k"][k_]) for k_ in th["k"])
        hk = dict((a.strip().strip("'"), b) for a, b in (x.split(":") for x in m.group(6).split(",")))
        ok &= num_close(hk.get("k=0.35"), th["h"]["k"]) and num_close(hk.get("k=1"), th["h"]["k1"])
        for ro, g in (("ratio", 7), ("direct", 8)):
            vals = m.group(g).split(",")
            ok &= len(vals) == P.T and all(num_close(s, x) for s, x in zip(vals, th["age"][ro]))
        ok &= num_close(m.group(9), th["FS"])
        chk.flag("log: calibration line of every configuration (theta0, theta_p, k_C, k, h, theta(t), FS)", ok,
                 m.group(1))
    chk.flag("log: a calibration line for every configuration", n_c == len(cal_vals))
    rx2 = re.compile(r"CUSUM grid against direct runs: largest relative difference ([\d.]+);")
    for ln in lines:
        m = rx2.search(ln)
        tag = ln.split(":")[0].replace("config ", "")
        if m and own["r2_by_conf"].get(tag) is not None:
            v = own["r2_by_conf"][tag]
            chk.flag("log: R2 direct CUSUM runs, largest relative difference per configuration (rebuilt arrays)",
                     num_close(m.group(1), v), f"{tag}: {m.group(1)} vs {v:.6f}")
    st = {k_: None for k_ in ("R2", "R0id", "R0", "R4")}
    for ln in lines:
        for k_, pre in (("R2", "R2 "), ("R0id", "R0 identities"), ("R0", "R0 reproduction"), ("R4", "R4 ")):
            if ln.startswith(pre):
                st[k_] = ln
    chk.flag("log: R2 statement agrees with this check (cells, factors, h grid, direct runs)",
             st["R2"] is not None and st["R2"].endswith("PASS") == own["r2_ok"], str(st["R2"]))
    chk.flag("log: R0 identities statement agrees with the records",
             st["R0id"] is not None and st["R0id"].endswith("PASS") == own["id_ok"], str(st["R0id"]))
    if P.smoke:
        chk.flag("log: R0 reproduction stated as not applicable to a smoke run",
                 st["R0"] is not None and "not applicable" in st["R0"], str(st["R0"]))
    else:
        chk.flag("log: R0 reproduction statement agrees with this check",
                 st["R0"] is not None and st["R0"].rstrip().endswith("PASS") == own["r0_ok"], str(st["R0"]))
    chk.flag("log: R4 statement PASS", st["R4"] is not None and st["R4"].endswith("PASS"), str(st["R4"]))


# ----------------------------------------------------------------------------------------
# R0
# ----------------------------------------------------------------------------------------
def check_identities(chk, cx):
    Z = cx.Z
    ok = True
    for ro in READOUTS:
        for grp in (("const_t0", "const_age", "band"), ("band_g", "band_g_add"), ("cusum_t0", "cusum_band", "cusum_probe")):
            for what in ("cnt", "any"):
                ref = Z[f"{grp[0]}__{ro}__{what}"][:, 0]
                for rn in grp[1:]:
                    same = bool(np.array_equal(Z[f"{rn}__{ro}__{what}"][:, 0], ref))
                    ok &= same
                    chk.flag("R0: identities at t0 (const_t0 = const_age = band, band_g = band_g_add, CUSUM k = 0.35)",
                             same, f"{cx.tag} {ro} {rn} {what}")
    return ok


def r0_compare(chk, P, recs):
    """recs: {configuration: {key: array}}. Band and probe of both readouts against E3.2 (evaluation
    arrays 0 ...), band (ratio) of a configuration with other evaluation arrays against E3.1."""
    e83 = P.e83
    ok, n = True, 0
    for (sig, first), Z in recs.items():
        if first == 0:
            f = REPO / R0_E32.format(run=e83.r0_e32_run, sig=sig)
            if not f.exists():
                chk.flag("R0: pinned reference records present", False, relpath(f))
                ok = False
                continue
            with np.load(f) as R:
                for rn in ("band", "probe"):
                    for ro in READOUTS:
                        for what in ("cnt", "any"):
                            a = Z[f"{rn}__{ro}__{what}"]
                            b = R[f"{rn}_{ro}__{what}"]
                            same = a.shape == b.shape and bool(np.array_equal(a, b))
                            ok &= same
                            n += 1
                            chk.flag("R0: band and probe of both readouts equal E3.2 (counts and alarmed inferences)",
                                     same, f"{sig:g} {rn} {ro} {what}")
        else:
            f = REPO / R0_E31.format(run=e83.r0_e31_run)
            if not f.exists():
                chk.flag("R0: pinned reference records present", False, relpath(f))
                ok = False
                continue
            with np.load(f) as R:
                ne = Z["band__ratio__cnt"].shape[0]
                for what, w31 in (("cnt", "cnt"), ("any", "anyc")):
                    b = R[w31][first:first + ne]
                    same = Z[f"band__ratio__{what}"].shape == b.shape and bool(np.array_equal(Z[f"band__ratio__{what}"], b))
                    ok &= same
                    n += 1
                    chk.flag("R0: band (ratio) of the configuration with arrays 500 ... equals E3.1 on those arrays",
                             same, f"{sig:g}/{first} {what}")
    chk.note("(note) R0 against the pinned records", f"{n} comparisons, E3.2 run {e83.r0_e32_run}, E3.1 run "
             f"{e83.r0_e31_run}")
    return ok and n > 0


# ----------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="results/E8.3/<runstamp>")
    ap.add_argument("--n-eval", type=int, default=None,
                    help="evaluation arrays rebuilt per configuration (default: every array of a smoke run, else 20)")
    ap.add_argument("--cal", choices=("all", "ends"), default="all",
                    help="all: every calibration in full; ends: the first and the primary configuration in full")
    ap.add_argument("--log", default=None, help="run log (default logs/E8.3/E8.3_<runstamp>.log)")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    out_lines = []

    def say(s, keep=False):
        print(s, flush=True)
        if keep:
            out_lines.append(s)

    say(f"# E8.3 independent check of {relpath(run)}", keep=True)
    chk = Checker()
    ties = TieStats()
    P = Plan(run)
    check_plan(chk, P)
    check_hashes(chk, P)
    tabs = Tabs(run)
    check_files_and_rows(chk, P, tabs)
    cfg, e3 = E1Config(), E3Config()
    p = physics_params(cfg)
    n_sub_req = args.n_eval if args.n_eval is not None else (int(P.e83.n_eval) if P.smoke else 20)
    cal_cache, prim, cal_vals = {}, None, {}
    own = {"r2_ok": True, "id_ok": True, "r0_ok": False, "r2_by_conf": {}}
    fstat = {"rows": 0, "trials": 0}
    notes_cal, notes_eval, r0_recs = [], [], {}
    need_full = {s for ci, (s, f) in enumerate(P.confs) if args.cal == "all" or ci in (0, P.primary)}
    for ci, (sig, first) in enumerate(P.confs):
        cx = Conf(P, ci, sig, first)
        if cx.Z is None:
            continue
        say(f"# {cx.tag}: laws and calibration")
        cx.laws = laws_of(P, sig, p, e3)
        for ro in READOUTS:
            chk.rel("laws: rho of the band from build_laws equals model.r_moments (E3.1 ratio law, direct law)",
                    cx.laws["rho"][ro], cx.laws[f"rho_model_{ro}"], 1e-12, f"{cx.tag} {ro}")
        chk.rel("laws: sigma_p0 equal for both readouts (E[s^2](t0) = 1)", cx.laws["sp0"]["ratio"],
                cx.laws["sp0"]["direct"], 1e-15, cx.tag)
        if sig not in cal_cache:
            cal_cache[sig] = calibrate(P, cfg, e3, sig, cx.si, cx.laws, sig in need_full, say)
            notes_cal.append(f"sigma_nu {sig:g} {'in full' if sig in need_full else 'theta0, age table, FS, q_g'}")
        cx.cal = cal_cache[sig]
        check_conf_records(chk, P, cx, tabs, ties, say)
        cal_vals[cx.tag] = cx.th
        n_sub = min(n_sub_req, cx.n_eval)
        pos = fault_positions(P, cx)
        arrs = eval_arrays(chk, P, cfg, e3, cx, n_sub)
        acc = {}
        for ti, t in enumerate(P.t_grid):
            D = data_at(arrs, t, cfg)
            for ro in READOUTS:
                H = check_eval_t(chk, P, cx, D, ro, ti, n_sub, acc)
                if ti in P.fault_ti:
                    check_faults_t(chk, P, cx, D, arrs, H, ro, ti, pos, n_sub, cfg, fstat)
                del H
            say(f"#   {cx.tag} t/t0 {t:g}: rebuilt")
        del arrs, D
        cx._sub = {}
        compare_pooled(chk, P, cx, acc, n_sub)
        r2n = min(int(P.e83.r2_arrays), n_sub)
        r2v = acc.get("r2")
        if r2n == int(P.e83.r2_arrays):
            own["r2_by_conf"][cx.tag] = r2v
            chk.flag("R2: interpolated CUSUM counts within r2_tol of direct runs (first r2_arrays arrays, every t)",
                     r2v is not None and r2v <= P.e83.r2_tol, f"{cx.tag} {r2v}")
        chk.note(f"(info) {cx.tag}: R2 direct CUSUM runs on {r2n} arrays, largest |interp - direct| / direct",
                 f"{r2v:.4f}" if r2v is not None else "none")
        notes_eval.append(f"{cx.tag} {n_sub} of {cx.n_eval}")
        det = check_detection_records(chk, P, cx, tabs, ties, pos, say)
        own["id_ok"] &= check_identities(chk, cx)
        if not P.smoke:
            r0_recs[(sig, first)] = {k_: cx.Z[k_] for k_ in cx.keys
                                     if re.match(r"^(band|probe)__(ratio|direct)__(cnt|any)$", k_)}
        if ci == P.primary:
            prim = {"cx": cx, "det": det, "pdet": json.loads((P.run / "partial" / f"{cx.tag}.json").read_text(
                encoding="utf-8")).get("primary_det", {})}
        else:
            cx.Z.close()
    own["r2_ok"] = all(it["bad"] == 0 and it["n"] > 0 for name, it in chk.items.items() if name.startswith("R2"))
    chk.note("(note) calibration rebuilt from every calibration array", "; ".join(notes_cal))
    chk.note("(note) evaluation arrays rebuilt at every t, with their fault trials", "; ".join(notes_eval))
    chk.note("(info) fault trials rebuilt", f"{fstat['trials']} trials over faults, readouts and t; {fstat['rows']} "
             "fault, readout, t, rule and state blocks compared")
    prim_vals = check_primary(chk, P, tabs, prim, ties)
    if prim is not None:
        prim["cx"].Z.close()
    if P.smoke:
        chk.note("(note) R0 against E3.2 / E3.1", "not applicable to a smoke run (other sizes); identities at t0 checked")
    else:
        own["r0_ok"] = r0_compare(chk, P, r0_recs)
    log_path = Path(args.log).resolve() if args.log else find_log(run, P.cj.get("runstamp", run.name))
    check_log(chk, P, tabs, log_path, prim_vals, cal_vals, own)
    zr = [r for r in tabs.raw["det_contrasts"] if r["excess_minus_band"] != ""
          and 0.0 < abs(fnum(r["excess_minus_band"])) < 1e-12]
    chk.note("(info) det_contrasts.csv rows whose paired difference is 0 up to rounding (0 < |value| < 1e-12)",
             f"{len(zr)} of {sum(1 for r in tabs.raw['det_contrasts'] if r['excess_minus_band'] != '')}"
             + (f"; their p_bca {min(fnum(r['p_bca']) for r in zr):.4g} to {max(fnum(r['p_bca']) for r in zr):.4g} "
                f"(exact zeros: 1)" if zr else ""))
    chk.note("(info) BCa rows reproduced only with a near-tie resolution / tie-dominated / of",
             f"{ties.via_ties} / {ties.dominated} / {ties.n}"
             + (f"; excess contrasts with the jackknife over the arrays holding trials: {ties.jk_empty}"
                if ties.jk_empty else ""))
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
