#!/usr/bin/env python3
"""E8.4 check R3: an independent check of one E8.4 run.

Written from experiments/E8.4/E8_4_protocol.md, E8.3's protocol (the rule definitions), the plans
(experiments/E8.4/E8_4_config.py, E3_1_config.py, E3_2_config.py and the run's config.json) and the modules the
protocol names: build_array of E3.1 (the arrays), build_laws of E3.2 (the laws of the band and the probe),
percentile_interval of E3.1, physics_params and the library (encodings, checksum). The experiment code
of E8.4 and E8.3 is neither read nor imported; E8's estimator and the CUSUM are written here from their
definitions.

Checks (one run directory, smoke or full; every size is read from the run's plan):
  1  plan and files: the plan of config.json against E8_4_config, E3_1_config, E3_2_config and the constants of
     the protocol (a smoke run must have exactly the smoke sizes n_mvm 300, n_boot 200, n_ref_mc 20000, n_cal 20,
     n_eval 12, n_trials 200, t_list 1 and 100); the hashed inputs equal the files now (the experiment code is not
     compared, and this script's own hash is only reported); the outputs are present;
  2  calibration rebuilt from every calibration array at t0 (E3.1 branches 15/16, float32 residuals): theta0,
     theta_p, the four EWMA thresholds, sigma_p0, h for k = 0.35 and 1.0 (with the bracket of the bisection),
     against calibration.csv and the calibration line of the log;
  3  fault positions regenerated from SeedSequence([20261233, 87]); for the first --n-trials trials of every fault
     (every trial of a smoke run, 100 per fault otherwise) at every t, readout, form and rule: the faulty and the
     fault-free alarm sequences over the horizon rebuilt, and the per-trial window excess counts, cumulative
     excess counts and first alarms compared with the records; the excess trajectory against the mean of the
     rebuilt per-trial excess where every trial is rebuilt; the healthy band counts of the rebuilt arrays; R1;
  4  from the records: the bootstrap weights regenerated; every row of transient.csv recomputed (window excess
     rates, cumulative excess alarms, their percentile intervals, first-alarm shares, n_trials, horizon); the
     trajectory against the per-trial window and cumulative counts of every record; the record key set; the log
     lines (first, calibration, written, one summary line per t, fault and rule, R1, R0, R4, last);
  5  R0 (full run only): the calibration equal to E8.3's calibration.csv (sigma_nu 0.02, arrays 0 ... 499,
     readout both) and the healthy band counts with the ratio readout equal to E3.1's counts of arrays 0 ... 499.

Readings of the protocol where it leaves a choice (stated so that a mismatch can be traced):
  - fault positions: for every device fault in the order of the fault table, five vectors of n_trials draws
    integers(0, bound, n_trials) from one generator: array (bound n_eval), row (128), data column (128; its group
    is the column divided by m), device of the pair (2; 0 is the positive device), sign (2; 0 is +1);
    checksum_column_open has one trial per evaluation array, in the group 0;
  - streams: inference n of the horizon is inference n mod N of the array's stream (circular passes); the faulty
    and the fault-free stream of a trial are those of the same group and the same inputs;
  - the probe residual P(t) is the all-ones residual of the healthy array at the same t, read before the fault
    (float32); sc is the ratio scale s(t) of the array with the ratio readout and 1 with the direct readout;
  - the change of a fault is added in float64 to the stored float32 residual without a second rounding; the
    checksum output used by the column fault is rounded to float32; the residual change of a device fault is
    -lambda x_i e(t) with e(t) = bs (g_new - g0) exp(-nu ln t), bs = +1 for the positive device, g_new =
    max(g0 + sign delta, g0_floor); of the open checksum output -y_ck(n) with the checksum output of group 0 of
    inference n;
  - ramps: the full change of inference n (0-based) of the horizon is multiplied by min(1, (n + 1) / T);
  - theta0 is the (1 - FPR0) quantile of |s r| at t0 (s(t0) = 1, so the readouts coincide; checked), theta_p that
    of |r - x-bar P|; the EWMA thresholds are quantiles of |r| / sqrt(v), v the estimator of E8 started at the
    stream mean and run over three circular passes (the state before inference n of the last pass); the quantiles
    are numpy's linear ones over all arrays, inferences and groups; h: 50 bisection steps in log h on [0.3, 200],
    the smallest h whose pooled alarm rate over all calibration arrays at t0 is at most FPR0, the CUSUM on
    x = (r - x-bar P) / sigma_p0 (sigma_p0 the t0 value of the law of the probe statistic from build_laws);
  - EWMA rules on the horizon: the state starts at the healthy steady state of the group (g) or of the mean of
    z^2 over the K groups (p), the first inference of the horizon being inference 0, and is fed z^2 of the stream
    of the horizon (for the pooled estimator the group's z^2 replaced by that of the faulty stream, then the mean
    over the K groups); the alarm compares |z_n| / sqrt(v before n) with k (strictly greater);
  - band: |z| > theta0 rho(t); probe: |sc (r - x-bar_n P)| > theta_p rho_p(t); both with the laws of build_laws;
    cusum_probe and cusum_probe_k1: x_n = sc (r_n - x-bar_n P) / (sigma_p0 rho_p(t)) with one division, S+ = S- = 0
    before the first inference of the horizon, alarm when S+ > h or S- > h, then both reset;
  - first alarm: the 0-based inference index, the horizon when there is none; "within n" is index < n; windows
    are cut at the horizon (a window starting at or after it is dropped, as is a cumulative point beyond it, and a
    first-alarm limit beyond it), and the column names carry the cut end;
  - estimates are unweighted means over the trials of a record; the excess trajectory is the unweighted mean of the
    per-trial excess; a replicate is the mean over the trials with each trial weighted by the weight of its array,
    sum(w x) / sum(w), and an interval is numpy's 2.5 and 97.5 percentiles of the replicates (E3.1's
    percentile_interval); the weights are n_boot rows of integers(0, n_eval, n_eval) from
    SeedSequence([20261233, 88]) with bincount;
  - healthy band counts: per array and group over one pass of the N inferences, at the readout of the record;
  - the key of a time point in the records is the t formatted with "g" (t1, t100, t10000); another spelling that
    occurs in the records is taken when "g" does not occur;
  - the summary lines of the log are those of the ratio readout and the abrupt form, the window 1024-4096 is
    shown as "-" when the horizon cuts it off, and numbers are compared to their printed digits;
  - R0 on a full run: the E8.3 rows with sigma_nu 0.02, first evaluation array 0, readout both, t/t0 = 1.

Usage (from the repository root):
  python3 -B experiments/E8.4/independent/e84_check.py --run results/E8.4/<runstamp> [--n-trials N] [--log FILE]
The report is printed and written to <run>/independent_check.txt, one line per check item with the numbers of
agreeing and differing values and the worst case; the last line is "R3 independent check: PASS" or "FAIL".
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
from E8_4_config import (E84Config, FAULTS as PLAN_FAULTS, FORMS as PLAN_FORMS,  # noqa: E402
                         READOUTS as PLAN_READOUTS, RULES as PLAN_RULES)
from E3_validity_domain_scan import physics_params  # noqa: E402
from E3_1_backtest_scale import build_array, percentile_interval  # noqa: E402
from E3_2_ratio_robustness import build_laws  # noqa: E402

# ----------------------------------------------------------------------------------------
# what the protocol fixes
# ----------------------------------------------------------------------------------------
ENC, M_, C_, SIG = "b", 16, 1, 0.02
FPR0 = 0.01
READOUTS = ("ratio", "direct")
PROTOCOL_RULES = ("band", "probe", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10", "cusum_probe", "cusum_probe_k1")
PROTOCOL_FAULTS = (("device_0.3", "device", 0.3), ("device_0.95", "device", 0.95),
                   ("checksum_column_open", "column", 0.0))
PROTOCOL_FORMS = (("abrupt", 0), ("ramp256", 256), ("ramp4096", 4096))
PROTOCOL_E84 = dict(sigma_nu=0.02, m=16, c=1, ewma_shifts=[6, 10], ewma_passes=3, passes=3, cusum_k=0.35,
                    cusum_k_large=1.0, h_bisect=50, h_min=0.3, h_max=200.0,
                    windows=[[0, 16], [16, 64], [64, 256], [256, 1024], [1024, 4096], [4096, 6000]],
                    cum_points=[16, 64, 256, 1024, 4096, 6000], seed_base=20261233, branch_fault=87,
                    branch_bootstrap=88, r0_e83_run="20261220_1605", r0_e31_run="20261220_0404")
PROTOCOL_E84_FULL = dict(n_cal=500, n_eval=500, t_list=[1.0, 100.0, 10000.0], n_trials=2000)
PROTOCOL_E84_SMOKE = dict(n_cal=20, n_eval=12, t_list=[1.0, 100.0], n_trials=200)
PROTOCOL_E31 = dict(branch_cal_device=15, branch_cal_inputs=16, branch_eval_device=25, branch_eval_inputs=26,
                    hist_lo=0.25, hist_hi=4.0, hist_bins=2048, ci_level=0.95, window_lo=0.9, window_hi=1.1,
                    fpr_budget_ucb=0.015)
PROTOCOL_E31_FULL = dict(n_mvm=2000, n_boot=2000)
PROTOCOL_E31_SMOKE = dict(n_mvm=300, n_boot=200)
PROTOCOL_E32_SMOKE = dict(n_ref_mc=20000)
CODE_UNDER_TEST = "experiments/E8.4/E8_4_transient_scale.py"
THIS_SCRIPT = "experiments/E8.4/independent/e84_check.py"
NEEDED_INPUTS = ("experiments/E8.4/E8_4_config.py", "experiments/E8.4/E8_4_protocol.md", "experiments/E8.3/E8_3_config.py",
                 "experiments/E3.1/E3_1_backtest_scale.py", "experiments/E3.2/E3_2_ratio_robustness.py",
                 "experiments/E3.1/E3_1_config.py", "experiments/E3.2/E3_2_config.py", "experiments/E3/E3_config.py",
                 "experiments/E1/E1_config.py", "experiments/E3/E3_validity_domain_scan.py",
                 "src/pcm_drift/encodings.py", "src/pcm_drift/checksum.py", "src/pcm_drift/model.py")
R0_E83 = "results/E8.3/{run}/calibration.csv"
R0_E31 = "results/E3.1/{run}/counts/b_s0.02_m16_c1_ratio.npz"
DEFAULT_FULL_TRIALS = 2000
INTERVAL_LABEL = "eval_only_thresholds_fixed"
CAL_CLASSES = ("plain", "probe", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10", "cusum_h_k0.35", "cusum_h_k1",
               "sigma_p0")

TOL_REC = 1e-12       # values recomputed from records (relative)
TOL_K = 1e-12         # thresholds from other summation orders (relative)
TOL_H = 1e-9          # CUSUM h from 50 bisection steps (relative)
TOL_SUM = 1e-9        # sums of the trajectory against the window counts (scaled)
TOL_INT = 1e-11       # interval ends, scaled to the largest value of the column group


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
    """Collects, for every named check item, how many values agree and differ and the worst case."""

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

    def _tally(self, it, d, mine, ref, where):
        it["n"] += d.size
        if d.size == 0:
            return
        tol = it["tol"]
        nb = int(np.count_nonzero(d > tol))
        it["bad"] += nb
        k = int(np.argmax(d))
        if d[k] > it["dev"] or (nb and not it["where"]):
            it["dev"] = float(d[k])
            idx = np.unravel_index(k, np.shape(mine))
            it["where"] = f"{where} {tuple(int(i) for i in idx)}".strip() if np.size(mine) > 1 else where
            it["info"] = f"{np.ravel(mine)[k]:.12g} vs {np.ravel(ref)[k]:.12g}"

    def rel(self, name, mine, ref, tol, where=""):
        it = self._item(name, "rel", tol)
        if not self._shape_ok(it, mine, ref, where):
            return
        mine = np.atleast_1d(np.asarray(mine, dtype=float))
        ref = np.atleast_1d(np.asarray(ref, dtype=float))
        self._tally(it, reldev(mine, ref).ravel(), mine, ref, where)

    def scaled(self, name, mine, ref, tol, where="", scale=None):
        """max |mine - ref| / scale, scale = max |ref| of the block unless given."""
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
        self._tally(it, d, mine, ref, where)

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

    def lines(self):
        ok_all = True
        out = []
        width = min(max((len(k) for k in self.items), default=40), 100)
        for name, it in self.items.items():
            if it["kind"] == "note":
                out.append(f"{name:<{width}}  {it['info']}")
                continue
            ok = it["bad"] == 0 and it["n"] > 0
            ok_all &= ok
            val = f"{it['n'] - it['bad']} agree, {it['bad']} differ"
            if it["kind"] in ("rel", "scaled"):
                val += f", worst {it['dev']:.1e} (tol {it['tol']:.0e})"
            elif it["kind"] == "exact" and it["bad"]:
                val += f", worst |diff| {it['dev']:g}"
            tail = ""
            if not ok:
                tail = f"  [worst at {it['where']}" + (f": {it['info']}" if it["info"] else "") + "]"
                if it["n"] == 0:
                    tail = "  [nothing compared]"
            out.append(f"{name:<{width}}  {val:<52} {'ok' if ok else 'MISMATCH'}{tail}")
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


def _tupled(v):
    return tuple(_tupled(x) for x in v) if isinstance(v, list) else v


def from_plan(cls, d):
    return cls(**{k: _tupled(v) for k, v in d.items()})


def _dec_tol(s):
    """Half a unit of the last printed digit of a decimal string (a little more), -1 if not a number."""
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


# ----------------------------------------------------------------------------------------
# the plan of the run
# ----------------------------------------------------------------------------------------
class Plan:
    def __init__(self, run):
        self.run = run
        self.cj = json.loads((run / "config.json").read_text(encoding="utf-8"))
        p = self.cj["plan"]
        self.raw = p
        self.e31 = from_plan(E31Config, p["e31"])
        self.e32 = from_plan(E32Config, p["e32"])
        self.e84 = from_plan(E84Config, p["e84"])
        self.rules = [str(r) for r in p["rules"]]
        self.faults = [(str(f), str(k), float(d)) for f, k, d in p["faults"]]
        self.forms = [(str(f), int(T)) for f, T in p["forms"]]
        self.smoke = bool(p.get("smoke", self.cj.get("cli_args", {}).get("smoke", False)))
        self.N = int(self.e31.n_mvm)
        self.K = 128 // M_
        self.passes = int(self.e84.passes)
        self.H = self.passes * self.N
        self.t_list = [float(t) for t in self.e84.t_list]
        self.n_cal, self.n_eval = int(self.e84.n_cal), int(self.e84.n_eval)
        self.B = int(self.e31.n_boot)
        # windows and cumulative points inside the horizon (a window is cut at the horizon, one that starts
        # at or after it is dropped; a point beyond the horizon is dropped)
        self.windows = [(int(lo), min(int(hi), self.H)) for lo, hi in self.e84.windows if int(lo) < self.H]
        self.cum_points = [int(c) for c in self.e84.cum_points if int(c) <= self.H]
        self.within = [n for n in (16, 256, 4096) if n <= self.H]
        self.n_trials_fault = {f: (self.n_eval if k == "column" else int(self.e84.n_trials))
                               for f, k, d in self.faults}


def check_plan(chk, P):
    cfg = E1Config()
    chk.flag("plan: rules equal the protocol's list and E8_4_config.RULES",
             tuple(P.rules) == PROTOCOL_RULES and tuple(PLAN_RULES) == PROTOCOL_RULES)
    chk.flag("plan: faults equal the protocol's list and E8_4_config.FAULTS",
             tuple(P.faults) == PROTOCOL_FAULTS and tuple(tuple(f) for f in PLAN_FAULTS) == PROTOCOL_FAULTS)
    chk.flag("plan: forms equal the protocol's list (ramps over 256 and 4096) and E8_4_config.FORMS",
             tuple(P.forms) == PROTOCOL_FORMS and tuple(tuple(f) for f in PLAN_FORMS) == PROTOCOL_FORMS)
    chk.flag("plan: readouts ratio and direct (E8_4_config.READOUTS)", tuple(PLAN_READOUTS) == READOUTS)
    chk.flag("plan: geometry R = C = 128, m = 16, K = 8 (E1Config)", cfg.R == 128 and cfg.C == 128 and P.K == 8)
    smoke_keys = {"e84": tuple(PROTOCOL_E84_SMOKE), "e31": tuple(PROTOCOL_E31_SMOKE), "e32": ("n_ref_mc",)}
    reduced = []
    for key, cls in (("e84", E84Config), ("e31", E31Config), ("e32", E32Config)):
        ref = jnorm(dataclasses.asdict(cls()))
        got = P.raw[key]
        diff = sorted(k for k in set(ref) | set(got) if ref.get(k) != got.get(k))
        allowed = smoke_keys[key] if P.smoke else ()
        bad = [k for k in diff if k not in allowed]
        chk.flag(f"plan: {key} of config.json equals its config module (smoke sizes aside)", not bad, ", ".join(bad))
        reduced += [f"{key}.{k} {got.get(k)}" for k in diff if k in allowed]
    chk.flag("plan: config.json 'config' equals the plan's e84", jnorm(P.cj.get("config")) == P.raw["e84"])
    for k, v in PROTOCOL_E84.items():
        chk.flag("plan: E8.4 constants of the protocol", jnorm(P.raw["e84"].get(k)) == jnorm(v), k)
    for k, v in PROTOCOL_E31.items():
        chk.flag("plan: E3.1 constants of the protocol (branches, cells, level, budget)",
                 jnorm(P.raw["e31"].get(k)) == jnorm(v), k)
    if P.smoke:
        for k, v in PROTOCOL_E84_SMOKE.items():
            chk.flag("plan: smoke sizes of E8.4 (n_cal 20, n_eval 12, n_trials 200, t_list 1 and 100)",
                     jnorm(P.raw["e84"].get(k)) == jnorm(v), k)
        for k, v in PROTOCOL_E31_SMOKE.items():
            chk.flag("plan: smoke sizes of E3.1 (n_mvm 300, n_boot 200)", jnorm(P.raw["e31"].get(k)) == jnorm(v), k)
        for k, v in PROTOCOL_E32_SMOKE.items():
            chk.flag("plan: smoke size of E3.2 (n_ref_mc 20000)", jnorm(P.raw["e32"].get(k)) == jnorm(v), k)
        chk.note("(note) smoke run: reduced sizes", "; ".join(reduced))
    else:
        for k, v in PROTOCOL_E84_FULL.items():
            chk.flag("plan: E8.4 sizes of the protocol (full run)", jnorm(P.raw["e84"].get(k)) == jnorm(v), k)
        for k, v in PROTOCOL_E31_FULL.items():
            chk.flag("plan: E3.1 sizes of the protocol (full run)", jnorm(P.raw["e31"].get(k)) == jnorm(v), k)
    chk.flag("plan: t_list starts at t0 and ascends, as the protocol's {1, 10^2, 10^4}",
             P.t_list[:1] == [1.0] and P.t_list == sorted(P.t_list) and set(P.t_list) <= {1.0, 100.0, 10000.0})
    chk.flag("plan: horizon = passes x N and the windows end at the protocol's horizon on a full run",
             P.H == P.passes * P.N and (P.smoke or P.H == 6000))
    chk.flag("plan: runstamp of config.json equals the run directory", P.cj.get("runstamp") == P.run.name,
             str(P.cj.get("runstamp")))


def check_hashes(chk, P):
    """Every hashed input of the run, except the experiment code (not read here) and this script, has the hash
    it had at the start of the run."""
    rec = present_names(P.cj.get("input_sha256", {}))
    bad, n = [], 0
    for k, v in rec.items():
        if k in (CODE_UNDER_TEST, THIS_SCRIPT):
            continue
        n += 1
        if not same_version(REPO, k, v):
            bad.append(k)
    chk.flag("files: hashed inputs of the run (plan, protocol, E8.3, E3.2/E3.1/E3/E1 and E9 to E11 modules, "
             "library) equal the files or a version of them in the history", n > 0 and not bad, ", ".join(bad) or "none recorded")
    for need in NEEDED_INPUTS:
        chk.flag("files: the inputs used here are among the run's hashed inputs", need in rec, need)
    chk.flag("files: the experiment code is among the run's hashed inputs (its hash is not compared)",
             CODE_UNDER_TEST in rec)
    mine = sha256(Path(__file__))
    chk.note("(note) check script hash at the start of the run",
             "none recorded (placeholder or absent)" if rec.get(THIS_SCRIPT) is None else
             ("equal to this script" if rec.get(THIS_SCRIPT) == mine else "differs from this script"))


def check_outputs(chk, P):
    run = P.run
    names = ("config.json", "transient.csv", "calibration.csv", "records/trajectories.npz")
    missing = [n for n in names if not (run / n).exists()]
    chk.flag("files: every output present (config.json, transient.csv, calibration.csv, records/trajectories.npz)",
             not missing, ", ".join(missing))


# ----------------------------------------------------------------------------------------
# estimators and rules
# ----------------------------------------------------------------------------------------
def ewma_steady(x, shift, passes):
    """E8's estimator of a stationary stream: the state before every sample on the last of `passes` circular
    passes, started at the stream mean. x (..., N) -> (..., N)."""
    alpha = 2.0 ** (-shift)
    n_s = x.shape[-1]
    xt = np.ascontiguousarray(np.moveaxis(x, -1, 0))
    v = x.mean(axis=-1)
    out = np.empty_like(xt)
    for p in range(passes):
        last = p == passes - 1
        for n in range(n_s):
            if last:
                out[n] = v
            v = v + alpha * (xt[n] - v)
    return np.moveaxis(out, 0, -1)


def ewma_before(x, v0, shift):
    """The state before every sample of x (..., H) started at v0 (broadcast to x.shape[:-1])."""
    alpha = 2.0 ** (-shift)
    xt = np.ascontiguousarray(np.moveaxis(x, -1, 0))
    v = np.array(np.broadcast_to(v0, x.shape[:-1]), dtype=float, copy=True)
    out = np.empty_like(xt)
    for n in range(xt.shape[0]):
        out[n] = v
        v = v + alpha * (xt[n] - v)
    return np.moveaxis(out, 0, -1)


def cusum_alarms(x, k, h, time_first=False):
    """Two-sided CUSUM with restart over x (..., H) in inference order (x (H, ...) with time_first): S+ = max(0,
    (S+ + x) - k), S- = max(0, (S- - x) - k), both 0 before the first sample; an alarm when S+ > h or S- > h,
    then both are reset to 0. Returns the alarm sequences in the layout of x as booleans."""
    xt = x if time_first else np.ascontiguousarray(np.moveaxis(x, -1, 0))
    sp = np.zeros(xt.shape[1:])
    sm = np.zeros(xt.shape[1:])
    al = np.zeros(xt.shape, bool)
    for n in range(xt.shape[0]):
        sp = np.maximum((sp + xt[n]) - k, 0.0)
        sm = np.maximum((sm - xt[n]) - k, 0.0)
        a = (sp > h) | (sm > h)
        al[n] = a
        sp = np.where(a, 0.0, sp)
        sm = np.where(a, 0.0, sm)
    return al if time_first else np.moveaxis(al, 0, -1)


def f32(a):
    return np.asarray(a).astype(np.float32).astype(np.float64)


# ----------------------------------------------------------------------------------------
# laws and calibration
# ----------------------------------------------------------------------------------------
def laws_of(P, p, e3):
    lw = build_laws((SIG, M_, C_), e3, P.e32, p, P.t_list)
    return {"rho": {ro: np.asarray(lw["base"][f"band_{ro}"], float) for ro in READOUTS},
            "rhop": {ro: np.asarray(lw["base"][f"probe_{ro}"], float) for ro in READOUTS},
            "sp0": {ro: float(lw["sig_abs"][f"probe_{ro}"][0]) for ro in READOUTS}}


def calibrate(P, cfg, e3, lw, say):
    """theta0, theta_p, the four EWMA thresholds, sigma_p0 and h of the two CUSUM rules from the calibration
    arrays (E3.1 branches 15/16) at t0."""
    e84, e31 = P.e84, P.e31
    nc, N, K, R = P.n_cal, P.N, P.K, cfg.R
    ones = np.ones((1, R))
    r0 = np.empty((nc, N, K))
    xb0 = np.empty((nc, N))
    P0 = np.empty((nc, K))
    s0 = np.empty(nc)
    for a in range(nc):
        st, lay, X = build_array(ENC, SIG, M_, C_, a, e31.branch_cal_device, e31.branch_cal_inputs, cfg, e3, N)
        M, _ = encodings.effective_matrix(st, lay, 1.0, False, cfg)
        r0[a] = f32(checksum.residuals(X @ M, lay))
        xb0[a] = X.mean(axis=1)
        P0[a] = f32(checksum.residuals(ones @ M, lay))[0]
        s0[a] = encodings._ratio_scale(st, 1.0, True)
    q = 1.0 - FPR0
    out = {"s0_dev": float(np.max(np.abs(s0 - 1.0)))}
    out["plain"] = float(np.quantile(np.abs(r0), q))
    out["plain_ratio"] = float(np.quantile(np.abs(s0[:, None, None] * r0), q))
    out["probe"] = float(np.quantile(np.abs(r0 - xb0[:, :, None] * P0[:, None, :]), q))
    z2 = r0 * r0
    for sh in e84.ewma_shifts:
        vg = ewma_steady(np.transpose(z2, (0, 2, 1)), int(sh), int(e84.ewma_passes))      # (nc, K, N)
        out[f"ewma_g{sh}"] = float(np.quantile(np.abs(r0) / np.sqrt(np.transpose(vg, (0, 2, 1))), q))
        vp = ewma_steady(z2.mean(axis=2), int(sh), int(e84.ewma_passes))                  # (nc, N)
        out[f"ewma_p{sh}"] = float(np.quantile(np.abs(r0) / np.sqrt(vp[:, :, None]), q))
    del z2
    out["sigma_p0"] = lw["sp0"]["ratio"]
    xt = np.ascontiguousarray(np.transpose((r0 - xb0[:, :, None] * P0[:, None, :]) / out["sigma_p0"], (1, 0, 2)))
    del r0
    tot = nc * N * K
    out["bracket"] = {}
    for key, kv in (("cusum_h_k0.35", float(e84.cusum_k)), ("cusum_h_k1", float(e84.cusum_k_large))):
        def rate(h, kv=kv):
            return float(cusum_alarms(xt, kv, h, time_first=True).sum()) / tot
        out["bracket"][key] = (rate(e84.h_min), rate(e84.h_max))
        lo, hi = math.log(e84.h_min), math.log(e84.h_max)
        for _ in range(int(e84.h_bisect)):
            mid = 0.5 * (lo + hi)
            if rate(math.exp(mid)) <= FPR0:
                hi = mid
            else:
                lo = mid
        out[key] = math.exp(hi)
    del xt
    say(f"#   calibration rebuilt from {nc} arrays")
    return out


# ----------------------------------------------------------------------------------------
# fault positions and the evaluation arrays
# ----------------------------------------------------------------------------------------
def fault_positions(P):
    """Positions of the device faults, drawn once from SeedSequence([seed_base, 87]) in the order of the fault
    table: array, row, data column, device of the pair, sign (each a vector of n_trials draws)."""
    e84 = P.e84
    g = np.random.default_rng(np.random.SeedSequence([e84.seed_base, e84.branch_fault]))
    n, nE = int(e84.n_trials), P.n_eval
    out = {}
    for fname, kind, d in P.faults:
        if kind != "device":
            continue
        aa = g.integers(0, nE, n)
        rr = g.integers(0, 128, n)
        cc = g.integers(0, 128, n)
        br = g.integers(0, 2, n)
        sg = np.where(g.integers(0, 2, n) == 0, 1.0, -1.0)
        out[fname] = (aa, rr, cc, br, sg)
    return out


def trial_lists(P, pos, n_sub):
    """For every fault the first n_sub trials: (array, group, row, device sign bs, full change, exponent)."""
    out = {}
    for fname, kind, d in P.faults:
        if kind == "column":
            n = min(n_sub, P.n_eval)
            out[fname] = dict(a=np.arange(n), k=np.zeros(n, int))
        else:
            aa, rr, cc, br, sg = pos[fname]
            n = min(n_sub, len(aa))
            out[fname] = dict(a=aa[:n].astype(int), k=(cc[:n] // M_).astype(int), row=rr[:n].astype(int),
                              col=cc[:n].astype(int), br=br[:n].astype(int), sg=sg[:n])
    return out


def build_eval_data(P, cfg, e3, trials, say):
    """Rebuild the evaluation arrays that hold the trials: per array and t the float32 residuals, the probe
    residual, the ratio scale and the checksum output of group 0; per device trial the input column of its
    row and the change of its conductance."""
    e31 = P.e31
    need = sorted({int(a) for tr in trials.values() for a in tr["a"]})
    by_a = {}
    for fname, kind, d in P.faults:
        if kind != "device":
            continue
        tr = trials[fname]
        for j in range(len(tr["a"])):
            by_a.setdefault(int(tr["a"][j]), []).append((fname, j, d))
    ones = np.ones((1, cfg.R))
    arrs = {}
    for a in need:
        st, lay, X = build_array(ENC, SIG, M_, C_, a, e31.branch_eval_device, e31.branch_eval_inputs, cfg, e3, P.N)
        rec = dict(xbar=X.mean(axis=1), t={})
        for t in P.t_list:
            M, _ = encodings.effective_matrix(st, lay, float(t), False, cfg)
            Y = X @ M
            rec["t"][t] = dict(r=f32(checksum.residuals(Y, lay)), P=f32(checksum.residuals(ones @ M, lay))[0],
                               s=float(encodings._ratio_scale(st, float(t), True)),
                               yck0=f32(Y[:, cfg.C]))
        rec["lam"] = lay.lam
        for fname, j, d in by_a.get(a, []):
            tr = trials[fname]
            i_r, j_c, b_r, s_g = int(tr["row"][j]), int(tr["col"][j]), int(tr["br"][j]), float(tr["sg"][j])
            pc = lay.pos_cols[j_c] if b_r == 0 else lay.neg_cols[j_c]
            g0, nu = float(st.g0[i_r, pc]), float(st.nu[i_r, pc])
            gn = max(g0 + s_g * d, cfg.g0_floor)
            bs = 1.0 if b_r == 0 else -1.0
            rec.setdefault("dev", {})[(fname, j)] = dict(xi=X[:, i_r].copy(), de0=bs * (gn - g0), nu=nu)
        arrs[a] = rec
    say(f"#   evaluation: {len(need)} arrays rebuilt at {len(P.t_list)} time points")
    return arrs


# ----------------------------------------------------------------------------------------
# the alarm sequences of one block of trials
# ----------------------------------------------------------------------------------------
def ramp_factors(P):
    n = np.arange(P.H)
    return np.stack([np.ones(P.H) if T == 0 else np.minimum(1.0, (n + 1.0) / T) for _, T in P.forms])


def tile(x, passes):
    return np.concatenate([x] * passes, axis=-1)


def block_alarms(P, th, lw, ro, ti, fname, kind, d, tr, arrs, t, lo, hi):
    """Faulty (n, forms, H) and healthy (n, H) alarm sequences of every rule for the trials lo ... hi of a
    fault at time t with readout ro."""
    N, H, K = P.N, P.H, P.K
    L = math.log(t)
    n = hi - lo
    rh = np.empty((n, N))
    dr = np.empty((n, N))
    xb = np.empty((n, N))
    Ph = np.empty(n)
    sc = np.empty(n)
    z2h = np.empty((n, N, K))
    for q in range(n):
        j = lo + q
        a, k = int(tr["a"][j]), int(tr["k"][j])
        A = arrs[a]
        Dt = A["t"][t]
        rh[q] = Dt["r"][:, k]
        xb[q] = A["xbar"]
        Ph[q] = Dt["P"][k]
        sc[q] = Dt["s"] if ro == "ratio" else 1.0
        z = sc[q] * Dt["r"]
        z2h[q] = z * z
        if kind == "column":
            dr[q] = -Dt["yck0"]
        else:
            dv = A["dev"][(fname, j)]
            e = dv["de0"] * np.exp(-dv["nu"] * L)
            dr[q] = -A["lam"] * dv["xi"] * e
    f = ramp_factors(P)                                     # (forms, H)
    rht, drt, xbt = tile(rh, P.passes), tile(dr, P.passes), tile(xb, P.passes)
    rf = rht[:, None, :] + f[None, :, :] * drt[:, None, :]  # faulty residual (n, forms, H)
    scc = sc[:, None]
    zf = scc[:, :, None] * rf
    zh = scc * rht
    pr_f = rf - xbt[:, None, :] * Ph[:, None, None]
    pr_h = rht - xbt * Ph[:, None]
    out = {}
    for rn in P.rules:
        if rn == "band":
            thr = th["plain"] * lw["rho"][ro][ti]
            out[rn] = (np.abs(zf) > thr, np.abs(zh) > thr)
        elif rn == "probe":
            thr = th["probe"] * lw["rhop"][ro][ti]
            out[rn] = (np.abs(sc[:, None, None] * pr_f) > thr, np.abs(scc * pr_h) > thr)
        elif rn.startswith("ewma"):
            sh = int(rn[6:])
            k_thr = th[rn]
            if rn.startswith("ewma_g"):
                gh = np.stack([z2h[q][:, int(tr["k"][lo + q])] for q in range(n)])          # (n, N)
                v0 = ewma_steady(gh, sh, int(P.e84.ewma_passes))[:, 0]
                vh = ewma_before(tile(gh, P.passes), v0, sh)
                vf = ewma_before(zf * zf, v0[:, None], sh)
            else:
                ph = z2h.mean(axis=2)                                                         # (n, N)
                v0 = ewma_steady(ph, sh, int(P.e84.ewma_passes))[:, 0]
                vh = ewma_before(tile(ph, P.passes), v0, sh)
                z2t = np.concatenate([z2h] * P.passes, axis=1)                                # (n, H, K)
                vf = np.empty(zf.shape)
                for fi in range(zf.shape[1]):
                    w = z2t.copy()
                    for q in range(n):
                        w[q, :, int(tr["k"][lo + q])] = zf[q, fi] * zf[q, fi]
                    vf[:, fi] = ewma_before(w.mean(axis=2), v0, sh)
                del z2t
            out[rn] = (np.abs(zf) / np.sqrt(vf) > k_thr, np.abs(zh) / np.sqrt(vh) > k_thr)
        else:   # cusum
            kv = P.e84.cusum_k if rn == "cusum_probe" else P.e84.cusum_k_large
            h = th["cusum_h_k0.35"] if rn == "cusum_probe" else th["cusum_h_k1"]
            den = lw["sp0"][ro] * lw["rhop"][ro][ti]
            xf = sc[:, None, None] * pr_f / den
            xh = scc * pr_h / den
            out[rn] = (cusum_alarms(xf, kv, h), cusum_alarms(xh, kv, h))
    return out


def summarize(P, alf, alh):
    """Per trial: window excess counts, cumulative excess counts, first alarms (H when none)."""
    H = P.H
    ex = alf.astype(np.int32) - alh[:, None, :].astype(np.int32)            # (n, forms, H)
    cs = np.concatenate([np.zeros(ex.shape[:2] + (1,), np.int64), np.cumsum(ex, axis=-1, dtype=np.int64)], axis=-1)
    win = np.stack([cs[..., hi] - cs[..., lo] for lo, hi in P.windows], axis=-1)       # (n, forms, W)
    cum = np.stack([cs[..., c] for c in P.cum_points], axis=-1)
    ff = np.where(alf.any(axis=-1), alf.argmax(axis=-1), H)
    fh = np.where(alh.any(axis=-1), alh.argmax(axis=-1), H)
    return dict(win=win, cum=cum, ff=ff, fh=fh, ex=ex)


def t_tag(keys, t):
    """The record key prefix of a time point: the first spelling that occurs in the records."""
    cands = [f"{t:g}", f"{t:.6g}", f"{t:.0f}", repr(float(t)), f"{t:.0e}", f"{t:e}"]
    for c in cands:
        if any(k.startswith(f"t{c}__") for k in keys):
            return c
    return cands[0]


# ----------------------------------------------------------------------------------------
# calibration against calibration.csv and the log
# ----------------------------------------------------------------------------------------
def check_calibration(chk, P, th, run):
    rows = read_csv(run / "calibration.csv")
    got = {r["class"]: float(r["value"]) for r in rows}
    chk.flag("calibration.csv: the nine classes, once each", sorted(got) == sorted(CAL_CLASSES) and len(rows) == 9,
             ",".join(sorted(got)))
    for c in CAL_CLASSES:
        tol = TOL_H if c.startswith("cusum_h") else TOL_K
        chk.rel("calibration: theta0, theta_p, the four EWMA k, h for k = 0.35 and 1.0, sigma_p0 against "
                "calibration.csv", th[c], got.get(c, math.nan), tol, c)
    chk.flag("calibration: the h bisection range brackets FPR0 (rate above at h_min, at most at h_max)",
             all(b[0] > FPR0 >= b[1] for b in th["bracket"].values()), str(th["bracket"]))
    chk.rel("calibration: theta0 of the ratio readout (s at t0) equals that of the direct readout", th["plain_ratio"],
            th["plain"], 1e-15, "theta0")
    return got


def check_log(chk, P, log_path, th, ntab, ncal, nkeys, r1_ok, r0_ok, hashes_ok, rows):
    if not log_path.exists():
        chk.flag("log: run log present", False, relpath(log_path))
        return
    chk.note("(note) run log", relpath(log_path))
    lines = [ln.split(" INFO ", 1)[1] if " INFO " in ln else ln
             for ln in log_path.read_text(encoding="utf-8").splitlines()]
    stamp = P.run.name
    nf, nfo = len(P.faults), len(P.forms)
    start = f"E8.4 run {stamp} starting (smoke={P.smoke}, {len(P.rules)} rules, 2 readouts, {nf} faults, " \
            f"{nfo} forms, horizon {P.H})"
    chk.flag("log: the first line (run, smoke flag, numbers of rules, readouts, faults, forms, horizon)",
             bool(lines) and lines[0] == start, lines[0] if lines else "empty log")
    cal = [ln for ln in lines if ln.startswith("calibration:")]
    ok = len(cal) == 1
    if ok:
        ln = cal[0]
        vals = {}
        m = re.search(r"theta0 (\S+), theta_probe (\S+), ewma k \{(.*?)\}, sigma_p0 (\S+), h \{(.*?)\}", ln)
        ok = m is not None
        if ok:
            vals["plain"], vals["probe"], vals["sigma_p0"] = m.group(1), m.group(2), m.group(4)
            for nm, v in re.findall(r"'(\w+)': ([-+0-9.eE]+)", m.group(3)):
                vals[nm] = v
            hk = dict(re.findall(r"'(\w+)': ([-+0-9.eE]+)", m.group(5)))
            vals["cusum_h_k0.35"], vals["cusum_h_k1"] = hk.get("cusum_probe"), hk.get("cusum_probe_k1")
            for c in CAL_CLASSES:
                chk.flag("log: the calibration line (theta0, theta_probe, the EWMA k, sigma_p0, h) equals the "
                         "rebuilt values to the printed digits", vals.get(c) is not None and num_close(vals[c], th[c]), c)
    chk.flag("log: exactly one calibration line", ok and len(cal) == 1)
    done = [ln for ln in lines if re.match(r"^t/t0 \S+ done", ln)]
    chk.flag("log: one 'done' line per time point, in order",
             [ln.split()[1] for ln in done] == [f"{t:g}" for t in P.t_list], str(done))
    wr = [ln for ln in lines if ln.startswith("written:")]
    chk.flag("log: the written line gives the numbers of rows of transient.csv and calibration.csv and of arrays "
             "of the records",
             len(wr) == 1 and wr[0] == f"written: transient.csv ({ntab} rows), calibration.csv ({ncal}), "
             f"records/trajectories.npz ({nkeys} arrays)", wr[0] if wr else "none")
    pat = re.compile(r"^t/t0 (\S+) (\S+) (\w+): excess rate first 16 (\S+), 1024-4096 (\S+); excess alarms at (\d+) "
                     r"(\S+) \[(\S+), (\S+)\]$")
    seen = 0
    bad = []
    for ln in lines:
        m = pat.match(ln)
        if not m:
            continue
        seen += 1
        t, fa, ru = m.group(1), m.group(2), m.group(3)
        r = rows.get((tkey(float(t)), "ratio", fa, "abrupt", ru))
        if r is None:
            bad.append(ln)
            continue
        hi_w = min(4096, P.H)
        c1 = num_close(m.group(4), fnum(r["excess_rate_0_16"]))
        if (1024, hi_w) in P.windows:
            c2 = num_close(m.group(5), fnum(r[f"excess_rate_1024_{hi_w}"]))
        else:
            c2 = m.group(5) == "-"
        q = f"excess_alarms_{m.group(6)}"
        c3 = q in r and num_close(m.group(7), fnum(r[q]))
        c4 = c3 and num_close(m.group(8), fnum(r[q + "_lo"])) and num_close(m.group(9), fnum(r[q + "_hi"]))
        if not (c1 and c2 and c3 and c4):
            bad.append(ln)
    want = len(P.t_list) * nf * len(P.rules)
    chk.flag("log: one summary line per time point, fault and rule (ratio readout, abrupt form), equal to "
             "transient.csv to the printed digits", seen == want and not bad,
             f"{seen} of {want} lines" + (f"; first differing: {bad[0]}" if bad else ""))
    for tag, ok_mine, label in (("R1", r1_ok, "R1"), ("R4", hashes_ok, "R4")):
        ls = [ln for ln in lines if ln.startswith(tag + " ")]
        chk.flag(f"log: the {label} line says {'PASS' if ok_mine else 'FAIL'}, as rebuilt here",
                 len(ls) == 1 and ls[0].rstrip().endswith("PASS") == bool(ok_mine), ls[0] if ls else "none")
    ls = [ln for ln in lines if ln.startswith("R0 " if P.smoke else "R0 reproduction of E8.3 and E3.1:")]
    if P.smoke:
        chk.flag("log: the R0 line says it does not apply to a smoke run", len(ls) == 1 and "not applicable" in ls[0],
                 ls[0] if ls else "none")
    else:
        chk.flag("log: the R0 line says PASS exactly when R0 is reproduced here",
                 len(ls) == 1 and ls[0].rstrip().endswith("PASS") == bool(r0_ok), ls[0] if ls else "none")
    last = lines[-1] if lines else ""
    chk.flag("log: the last line (run complete, outputs traced to the run directory)",
             re.match(rf"^E8\.4 run {re.escape(stamp)} complete in [0-9.]+ s; every number above traces to "
                      rf"results/E8\.4/{re.escape(stamp)}$", last) is not None, last)
    chk.flag("log: no line with an error or a failure", not any(re.search(r"\b(ERROR|FAIL|Traceback)", ln)
                                                                for ln in lines))


# ----------------------------------------------------------------------------------------
# records: bootstrap weights, transient.csv, trajectories
# ----------------------------------------------------------------------------------------
def regenerate_weights(P):
    e84 = P.e84
    g = np.random.default_rng(np.random.SeedSequence([e84.seed_base, e84.branch_bootstrap]))
    return np.stack([np.bincount(g.integers(0, P.n_eval, P.n_eval), minlength=P.n_eval) for _ in range(P.B)])


def expected_keys(P, Z):
    keys = ["w_eval", "t_list"]
    for t in P.t_list:
        tg = t_tag(Z.files, t)
        for ro in READOUTS:
            keys.append(f"healthy_band_counts__t{tg}__{ro}")
            for fa, _, _ in P.faults:
                for fo, _ in P.forms:
                    for ru in P.rules:
                        keys += [f"t{tg}__{ro}__{fa}__{fo}__{ru}__{s}" for s in
                                 ("excess", "arr", "win", "cum", "first_f", "first_h")]
    return keys


def check_records_structure(chk, P, Z, we):
    exp = expected_keys(P, Z)
    chk.flag("records: the key set equals the protocol's (every t, readout, fault, form and rule with excess, arr, "
             "win, cum, first_f, first_h; healthy band counts; w_eval; t_list)",
             set(exp) == set(Z.files) and len(exp) == len(set(exp)),
             f"missing {sorted(set(exp) - set(Z.files))[:2]}, extra {sorted(set(Z.files) - set(exp))[:2]}")
    chk.exact("records: t_list equals the plan's", np.asarray(Z["t_list"], float), np.asarray(P.t_list, float))
    chk.exact("records: bootstrap weights regenerated from SeedSequence([seed_base, 88]) "
              "(integers(0, n_eval, n_eval) per replicate, bincount)", we, Z["w_eval"].astype(np.int64))
    chk.flag("records: every weight row sums to n_eval", bool((Z["w_eval"].sum(axis=1) == P.n_eval).all()))


def rep_stats(X, arr, we, n_eval):
    """Trial means (columns of X), and the replicate means with each trial weighted by the weight of its array."""
    S = np.zeros((n_eval, X.shape[1]))
    np.add.at(S, arr, X)
    c = np.bincount(arr, minlength=n_eval).astype(np.float64)
    R = (we @ S) / (we @ c)[:, None]
    return X.mean(axis=0), R


def check_transient(chk, P, run, Z, we):
    rows_l = read_csv(run / "transient.csv")
    W, C = P.windows, P.cum_points
    head = ["sigma_nu", "m", "c", "t_rel", "readout", "fault", "form", "ramp_T", "rule", "n_trials", "horizon",
            "interval"]
    for lo, hi in W:
        head += [f"excess_rate_{lo}_{hi}", f"excess_rate_{lo}_{hi}_lo", f"excess_rate_{lo}_{hi}_hi"]
    for c in C:
        head += [f"excess_alarms_{c}", f"excess_alarms_{c}_lo", f"excess_alarms_{c}_hi"]
    for n in P.within:
        head += [f"first_within_{n}", f"first_within_{n}_fault_free"]
    with open(run / "transient.csv", encoding="utf-8") as fh:
        got_head = fh.readline().strip().split(",")
    chk.flag("transient.csv: the columns (plan, windows cut at the horizon, cumulative points, first-alarm shares)",
             got_head == head, f"{got_head} vs {head}")
    rows = {}
    for r in rows_l:
        rows[(tkey(r["t_rel"]), r["readout"], r["fault"], r["form"], r["rule"])] = r
    want = [(tkey(t), ro, fa, fo, ru) for t in P.t_list for ro in READOUTS for fa, _, _ in P.faults
            for fo, _ in P.forms for ru in P.rules]
    chk.flag("transient.csv: one row per t, readout, fault, form and rule, none twice, none else",
             len(rows_l) == len(want) == len(rows) and set(rows) == set(want), f"{len(rows_l)} rows, {len(want)} expected")
    mine = {n: [] for n in ("rate", "rate_lo", "rate_hi", "cum", "cum_lo", "cum_hi", "fw", "fwf")}
    ref = {n: [] for n in mine}
    meta_bad = []
    traj = {"win": [0, 0], "cum": [0, 0], "int": [0, 0]}
    z_lens = np.array([hi - lo for lo, hi in W], float)
    ntr_of = {fa: P.n_trials_fault[fa] for fa, _, _ in P.faults}
    ramp_of = dict(P.forms)
    for key in want:
        r = rows.get(key)
        if r is None:
            continue
        tkv, ro, fa, fo, ru = key
        t = float(tkv)
        pre = f"t{t_tag(Z.files, t)}__{ro}__{fa}__{fo}__{ru}__"
        if any(pre + sfx not in Z.files for sfx in ("arr", "win", "cum", "first_f", "first_h", "excess")):
            chk.flag("transient.csv: the record of every row is present", False, "/".join(key))
            continue
        arr, win, cum = Z[pre + "arr"].astype(np.int64), Z[pre + "win"].astype(float), Z[pre + "cum"].astype(float)
        ff, fh, ex = Z[pre + "first_f"], Z[pre + "first_h"], Z[pre + "excess"]
        ntr = len(arr)
        meta = (fnum(r["sigma_nu"]) == SIG and int(r["m"]) == M_ and int(r["c"]) == C_ and int(r["ramp_T"]) == ramp_of[fo]
                and int(r["n_trials"]) == ntr == ntr_of[fa] and int(r["horizon"]) == P.H
                and r["interval"] == INTERVAL_LABEL)
        if not meta:
            meta_bad.append("/".join(key))
        X = np.concatenate([win / z_lens, cum], axis=1)
        est, R = rep_stats(X, arr, we, P.n_eval)
        lo_hi = np.array([percentile_interval(R[:, j], P.e31.ci_level) for j in range(X.shape[1])])
        nw = len(W)
        for j, (lo, hi) in enumerate(W):
            mine["rate"].append(est[j]); mine["rate_lo"].append(lo_hi[j, 0]); mine["rate_hi"].append(lo_hi[j, 1])
            b = f"excess_rate_{lo}_{hi}"
            ref["rate"].append(fnum(r[b])); ref["rate_lo"].append(fnum(r[b + "_lo"])); ref["rate_hi"].append(fnum(r[b + "_hi"]))
        for j, c in enumerate(C):
            mine["cum"].append(est[nw + j]); mine["cum_lo"].append(lo_hi[nw + j, 0]); mine["cum_hi"].append(lo_hi[nw + j, 1])
            b = f"excess_alarms_{c}"
            ref["cum"].append(fnum(r[b])); ref["cum_lo"].append(fnum(r[b + "_lo"])); ref["cum_hi"].append(fnum(r[b + "_hi"]))
        for n in P.within:
            mine["fw"].append(float((ff < n).mean())); ref["fw"].append(fnum(r[f"first_within_{n}"]))
            mine["fwf"].append(float((fh < n).mean())); ref["fwf"].append(fnum(r[f"first_within_{n}_fault_free"]))
        # the trajectory against the per-trial counts of the same record
        cs = np.concatenate([[0.0], np.cumsum(ex)])
        wsum = np.array([cs[hi] - cs[lo] for lo, hi in W])
        csum = np.array([cs[c] for c in C])
        chk.scaled("trajectory: window sums of the excess trajectory equal the mean per-trial window counts",
                   wsum, win.sum(axis=0) / ntr, TOL_SUM, "/".join(key), scale=1.0)
        chk.scaled("trajectory: cumulative sums of the excess trajectory equal the mean per-trial cumulative "
                   "counts", csum, cum.sum(axis=0) / ntr, TOL_SUM, "/".join(key), scale=1.0)
        chk.scaled("trajectory: the excess per inference is a multiple of 1 / n_trials (integer counts)",
                   ex * ntr - np.round(ex * ntr), np.zeros(len(ex)), TOL_SUM, "/".join(key), scale=1.0)
        ends = {hi: j for j, (lo, hi) in enumerate(W)}
        al = [(j, ends[c]) for j, c in enumerate(C) if c in ends]
        if al:
            chk.exact("records: cumulative counts at a window end equal the running sum of the window counts",
                      np.stack([cum[:, j] for j, _ in al], axis=1),
                      np.stack([win[:, :w + 1].sum(axis=1) for _, w in al], axis=1), "/".join(key))
        chk.flag("records: first alarms in [0, horizon], horizon meaning none", bool(((ff >= 0) & (ff <= P.H)).all()
                                                                                  and ((fh >= 0) & (fh <= P.H)).all()))
        chk.flag("records: trial arrays inside the evaluation ensemble", bool(((arr >= 0) & (arr < P.n_eval)).all()))
    chk.flag("transient.csv: sigma_nu, m, c, ramp_T, n_trials, horizon and the interval label of every row",
             not meta_bad, ", ".join(meta_bad[:2]))
    labels = {"rate": ("window excess rates", "estimates"), "rate_lo": ("window excess rates", "lower interval ends"),
              "rate_hi": ("window excess rates", "upper interval ends"),
              "cum": ("cumulative excess alarms", "estimates"),
              "cum_lo": ("cumulative excess alarms", "lower interval ends"),
              "cum_hi": ("cumulative excess alarms", "upper interval ends")}
    for nm in ("fw", "fwf"):
        chk.rel("transient.csv: first-alarm shares recomputed from the per-trial first alarms (faulty, fault-free)",
                np.array(mine[nm]), np.array(ref[nm]), 1e-15, nm)
    for nm, (grp, part) in labels.items():
        base = nm.split("_")[0]
        allref = np.concatenate([np.array(ref[base + s_]) for s_ in ("", "_lo", "_hi")])
        sc = float(np.max(np.abs(allref))) if allref.size else 1.0
        chk.scaled(f"transient.csv: {grp}, {part}, recomputed from the per-trial records (weights regenerated, "
                   f"percentile interval)", np.array(mine[nm]), np.array(ref[nm]),
                   TOL_INT if "_" in nm else TOL_REC, nm, scale=sc)


# ----------------------------------------------------------------------------------------
# the alarm sequences of a subset of trials against the records
# ----------------------------------------------------------------------------------------
def check_alarms(chk, P, th, lw, arrs, trials, Z, chunk, say):
    """Faulty and healthy alarm sequences of every rule, form, fault, readout and t for the rebuilt trials,
    against the per-trial records; R1; the healthy band counts of the rebuilt arrays."""
    N, H = P.N, P.H
    stat = dict(trials=0)
    for ti, t in enumerate(P.t_list):
        tg = t_tag(Z.files, t)
        for ro in READOUTS:
            # healthy band counts of every rebuilt array
            ia = sorted(arrs)
            thr = th["plain"] * lw["rho"][ro][ti]
            cnt = np.stack([(np.abs((arrs[a]["t"][t]["s"] if ro == "ratio" else 1.0) * arrs[a]["t"][t]["r"]) > thr
                             ).sum(axis=0) for a in ia])
            key = f"healthy_band_counts__t{tg}__{ro}"
            if key not in Z.files:
                chk.flag("healthy band counts are recorded for every t and readout", False, key)
                continue
            chk.exact("healthy band counts per array and group (one pass of N inferences) of the rebuilt arrays",
                      cnt, Z[key][ia], f"{key}")
            for fname, kind, d in P.faults:
                tr = trials[fname]
                nt = len(tr["a"])
                for lo in range(0, nt, chunk):
                    hi = min(nt, lo + chunk)
                    out = block_alarms(P, th, lw, ro, ti, fname, kind, d, tr, arrs, t, lo, hi)
                    for rn in P.rules:
                        alf, alh = out[rn]
                        if rn in ("band", "probe"):
                            a0 = alf[:, 0, :]
                            for q in range(1, P.passes):
                                chk.exact("R1: the band and the probe of an abrupt fault give the same alarms in "
                                          "every pass of the horizon", a0[:, q * N:(q + 1) * N], a0[:, :N],
                                          f"{ro} t={t:g} {fname} {rn} pass {q + 1}")
                        S = summarize(P, alf, alh)
                        for fi, (fo, _) in enumerate(P.forms):
                            pre = f"t{tg}__{ro}__{fname}__{fo}__{rn}__"
                            where = f"{ro} t={t:g} {fname} {fo} {rn}"
                            if any(pre + sfx not in Z.files for sfx in ("arr", "win", "cum", "first_f", "first_h",
                                                                         "excess")):
                                chk.flag("alarms: the records of every t, readout, fault, form and rule are present",
                                         False, where)
                                continue
                            chk.exact("alarms: trial arrays equal the regenerated positions",
                                      tr["a"][lo:hi], Z[pre + "arr"][lo:hi].astype(np.int64), where)
                            chk.exact("alarms: per-trial excess counts in the windows (rebuilt alarm sequences)",
                                      S["win"][:, fi], Z[pre + "win"][lo:hi].astype(np.int64), where)
                            chk.exact("alarms: per-trial cumulative excess counts", S["cum"][:, fi],
                                      Z[pre + "cum"][lo:hi].astype(np.int64), where)
                            chk.exact("alarms: first alarms of the faulty stream", S["ff"][:, fi],
                                      Z[pre + "first_f"][lo:hi].astype(np.int64), where)
                            chk.exact("alarms: first alarms of the fault-free stream", S["fh"],
                                      Z[pre + "first_h"][lo:hi].astype(np.int64), where)
                            if lo == 0 and hi == nt == P.n_trials_fault[fname]:
                                chk.rel("alarms: excess trajectory equals the mean of the rebuilt per-trial excess "
                                        "(every trial of the fault rebuilt)",
                                        S["ex"][:, fi].sum(axis=0) / nt, Z[pre + "excess"], TOL_REC, where)
                    stat["trials"] += hi - lo
        say(f"#   t/t0 {t:g}: alarm sequences rebuilt")
    return stat


# ----------------------------------------------------------------------------------------
# R0
# ----------------------------------------------------------------------------------------
def check_r0(chk, P, got_cal, Z):
    ok_before = {k: (v["bad"], v["n"]) for k, v in chk.items.items()}
    e83p = REPO / R0_E83.format(run=P.e84.r0_e83_run)
    e31p = REPO / R0_E31.format(run=P.e84.r0_e31_run)
    chk.flag("R0: the E8.3 calibration file and the E3.1 count file of the pinned runs exist",
             e83p.exists() and e31p.exists(), f"{relpath(e83p)} {relpath(e31p)}")
    if e83p.exists():
        ref = {}
        for r in read_csv(e83p):
            if (fnum(r["sigma_nu"]) == SIG and int(r["eval_first"]) == 0 and r["readout"] == "both"
                    and fnum(r["t_rel"]) == 1.0):
                ref[r["class"]] = float(r["value"])
        for c in CAL_CLASSES:
            if c == "sigma_p0":
                continue
            chk.rel("R0: calibration (theta0, theta_p, the four EWMA k, h for k = 0.35 and 1.0) equals E8.3's "
                    "calibration.csv (sigma_nu 0.02, arrays 0 ... 499)", got_cal.get(c, math.nan),
                    ref.get(c, math.nan), TOL_H if c.startswith("cusum_h") else TOL_K, c)
    if e31p.exists():
        E = np.load(e31p)
        tr = np.asarray(E["t_rel"], float)
        for t in P.t_list:
            ti = int(np.argmin(np.abs(tr - t)))
            chk.flag("R0: the time point is on E3.1's grid", float(tr[ti]) == t, f"t={t:g}")
            chk.exact("R0: healthy band counts (ratio readout, per array and group) equal E3.1's counts of "
                      "arrays 0 ... 499", Z[f"healthy_band_counts__t{t_tag(Z.files, t)}__ratio"].astype(np.int64),
                      E["cnt"][:P.n_eval, ti].astype(np.int64), f"t={t:g}")
    items = [k for k in chk.items if k.startswith("R0")]
    return all(chk.items[k]["bad"] == 0 and chk.items[k]["n"] > 0 for k in items)


def guarded(chk, name, fn, *args):
    """Run one stage; an exception becomes a failed item instead of ending the report."""
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001
        chk.flag(f"stage {name} ran to the end", False, f"{type(exc).__name__}: {exc}")
        return None


def find_log(run, stamp):
    out_root = run.resolve().parent
    root = out_root.parent.parent if out_root.parent.name.lower() == "results" else REPO
    return root / "logs" / "E8.4" / f"E8.4_{stamp}.log"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="results/E8.4/<runstamp>")
    ap.add_argument("--n-trials", type=int, default=None,
                    help="trials per fault whose alarm sequences are rebuilt (default: every trial of a smoke run, "
                         f"{DEFAULT_FULL_TRIALS} otherwise)")
    ap.add_argument("--log", default=None, help="run log (default logs/E8.4/E8.4_<runstamp>.log)")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    out_lines = []
    t_start = time.time()

    def say(s, keep=False):
        print(s, flush=True)
        if keep:
            out_lines.append(s)

    say(f"# E8.4 independent check of {relpath(run)}", keep=True)
    chk = Checker()
    P = Plan(run)
    check_plan(chk, P)
    check_hashes(chk, P)
    check_outputs(chk, P)
    cfg, e3 = E1Config(), E3Config()
    p = physics_params(cfg)
    n_sub = args.n_trials if args.n_trials is not None else (int(P.e84.n_trials) if P.smoke else DEFAULT_FULL_TRIALS)
    lw = laws_of(P, p, e3)
    chk.rel("laws: sigma_p0 equal for both readouts (E[s^2](t0) = 1)", lw["sp0"]["ratio"], lw["sp0"]["direct"], 1e-15)
    th = calibrate(P, cfg, e3, lw, say)
    got_cal = check_calibration(chk, P, th, run)
    Z = np.load(run / "records" / "trajectories.npz")
    we = regenerate_weights(P)
    guarded(chk, "records", check_records_structure, chk, P, Z, we)
    pos = fault_positions(P)
    trials = trial_lists(P, pos, n_sub)
    arrs = build_eval_data(P, cfg, e3, trials, say)
    for fname, kind, d in P.faults:
        if kind == "device" and f"t{t_tag(Z.files, P.t_list[0])}__ratio__{fname}__abrupt__band__arr" in Z.files:
            chk.exact("faults: positions of the device faults drawn from SeedSequence([20261233, 87]) in the order of "
                      "the fault table equal the recorded arrays",
                      pos[fname][0].astype(np.int64), Z[f"t{t_tag(Z.files, P.t_list[0])}__ratio__{fname}__abrupt__band__arr"
                                                       ].astype(np.int64), fname)
    stat = guarded(chk, "alarm sequences", check_alarms, chk, P, th, lw, arrs, trials, Z, 100, say) or dict(trials=0)
    chk.note("(info) trials rebuilt", f"{stat['trials']} trials over faults, readouts and t; "
             + ", ".join(f"{f}: {len(trials[f]['a'])} of {P.n_trials_fault[f]}" for f, _, _ in P.faults)
             + f"; {len(arrs)} evaluation arrays")
    guarded(chk, "transient.csv", check_transient, chk, P, run, Z, we)
    rows = {(tkey(r["t_rel"]), r["readout"], r["fault"], r["form"], r["rule"]): r
            for r in read_csv(run / "transient.csv")}
    r0_ok = False
    if P.smoke:
        chk.note("(note) R0 against E8.3 and E3.1", "not applicable to a smoke run (other sizes)")
    else:
        r0_ok = bool(guarded(chk, "R0", check_r0, chk, P, got_cal, Z))
    r1_ok = all(v["bad"] == 0 and v["n"] > 0 for k, v in chk.items.items() if k.startswith("R1"))
    hashes_ok = all(v["bad"] == 0 for k, v in chk.items.items() if k.startswith("files: hashed inputs"))
    log_path = Path(args.log).resolve() if args.log else find_log(run, P.cj.get("runstamp", run.name))
    guarded(chk, "log", check_log, chk, P, log_path, th, len(rows), len(got_cal), len(Z.files), r1_ok, r0_ok,
            hashes_ok, rows)
    chk.note("(info) time of the check", f"{time.time() - t_start:.0f} s")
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
