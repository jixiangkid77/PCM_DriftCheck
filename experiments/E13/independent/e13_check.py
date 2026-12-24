#!/usr/bin/env python3
"""E13 check R3: an independent check of one E13 run.

Built from experiments/E13/E13_protocol.md, the plan (experiments/E13/E13_config.py and the run's config.json) and
the modules the protocol names: the library (encodings, checksum, devices, drift_model, measured_model),
the arrays and interval helpers of E3_1_backtest_scale (build_array, bca_interval, percentile_interval),
the laws of E3_2_ratio_robustness.build_laws, the measured model of E9_measured_statistics (build, streams,
residuals_at, t_grid_of) and MeasuredLaw, and E11's bca_p. The run code of E13 is not used here.

Command line (from the repository root):

    python experiments/E13/independent/e13_check.py --run results/E13/<runstamp> [--n-eval N] [--cal all|subset]
                                                    [--log PATH]

Checks (every size is read from the run's plan; a smoke run lists its reduced sizes as a note):
  1  plan and files: config.json against E13_config, the config modules of E3.1, E3.2, E9 and E11 and the
     constants of the protocol; time grids; the list of configurations; the hashed inputs equal the files now
     (the run code and this script excepted); every output present; partial/<configuration>.json equal to the
     rows of the CSV files; the row sets of the CSV files;
  2  arrays: with a shared fraction of 0 the rebuilt arrays equal E3.1's build_array and E9's build, bit for
     bit, for every structure and quantity; the shared component enters as the protocol states;
  3  covariance terms: C_row, C_col and C_arr at every t from the definitions (Gauss-Hermite nodes, 401 target
     conductances, Monte Carlo rows of values), the laws with the term, rho and kappa; against the records
     (term_row, term_column, term_array, sigma_law_independent, sigma_law_with_covariance) and laws.csv;
  4  calibration: theta0 of every configuration from the calibration arrays (all arrays for every
     configuration with --cal all; with --cal subset, the default of a full run, all arrays for the baselines,
     for every configuration whose shared quantity is the programming deviation and for the first shared
     fraction of every structure with the drift exponent; the other exponent configurations are compared with
     the baseline's rebuilt value, since the residual at t0 does not contain the exponent) against the
     records, calibration.csv and the partial files;
  5  counts: for the first --n-eval evaluation arrays (every array of a smoke run, 20 otherwise) of every
     configuration, the counts per array, t and group of both bands and both readouts, and the sums of z^2,
     against the records;
  6  from the records: the bootstrap weights, every row of fpr.csv (rates, percentile intervals, array
     quantiles, share above 1.5 %), contrasts.csv (difference, BCa interval with the evaluation jackknife, p
     value) and laws.csv (empirical sigma, errors, rho of the law with the term); the run log (configuration
     lines, the lines of the laws, R0, R1, R4, the sizes of the files written);
  7  R1 from the records (f = 0: the two bands give the same counts; at t0 the bands coincide everywhere) and
     R0 on a full run: the baselines against the pinned E3.1, E3.2 and E11 records.

Readings of the protocol where it leaves a choice (stated so that a mismatch can be traced):
  - the shared normal S of one array is drawn with default_rng(SeedSequence([20261234, branch, array,
    structure index, quantity index])).standard_normal(n), the indices being the positions in
    E13_config.STRUCTURES and QUANTITIES; n = R (row), the number of physical columns 2 (C + K) (column) or 1
    (array); branch 131 for calibration and 132 for evaluation arrays;
  - physical columns: for the provisional model the order of the encoding builder (positive and negative device
    of every logical column interleaved); for the measured model, which has no physical layout in E9, the
    positive devices of the C + K logical columns first and then the negative ones;
  - the shared component replaces the standard normal of the programming deviation or of the drift exponent
    of every device of the array, in the order of the unchanged builder, by sqrt(1 - f) e + sqrt(f) S; the
    reference cell takes S for the array structure only; the other normals are the builder's own draws;
  - covariance terms: the Monte Carlo rows are default_rng(SeedSequence([law_seed, model index])).normal(0,
    w_sigma, (n_rows, m)), clipped to [-1, 1], with the checksum value of a row clip(c / m sum, -1, 1); the
    expectation over the device's own deviations uses Gauss-Hermite nodes (probabilists', normalised weights)
    over the programming deviation and the exponent; the zero floor of a programmed conductance and the clip
    of the exponent are those of the builders; the read noise has mean zero and is left out of m_d;
    Var_S is the weighted variance over the nodes; M_d of the data devices is the mean over all rows and all
    m data positions, of the checksum devices the mean over the rows; the stored terms are the three definitions
    for every structure, and the law uses C_row for row, C_col for column and C_row with C_arr for array;
  - the covariance law of the ratio readout is the ratio law times kappa(t) / kappa(t0), except for a drift
    exponent shared by the whole array, where it is the ratio law;
  - theta0 is numpy.quantile (linear) of |z| at t0 pooled over the calibration arrays, N inferences and K
    groups; the counts are the numbers of |z| strictly above the band; z of the provisional model is the
    float32-rounded residual (times the ratio scale), z of the measured model is the float64 residual of
    E9's residuals_at with one read state per time point and the ratio scale of the reference cell's reading at
    t0 over its reading at t;
  - the bands: independent, theta0 times the law of E3.2 (provisional) or of E11 (measured: the direct and
    ratio laws of MeasuredLaw, normalised at t0) for the readout; with_covariance, as the protocol states;
  - the bootstrap: default_rng(SeedSequence([20261234, 133, model index])), B replicates of
    bincount(integers(0, n_eval, n_eval)) one after the other, the same weights for every configuration of the
    model; B is the n_boot of the plan of E3.1 and E9 (200 in a smoke run, 2000 in a full run); the
    replicate rate is the weighted sum of the exceedances over the sum of the weights times N K; the interval is
    E3.1's percentile_interval; the contrast uses the difference of the two replicate rates, its estimate, the
    jackknife (leave one evaluation array out) of the difference, E3.1's bca_interval and E11's bca_p;
  - array quantiles are numpy.percentile (linear) of the per-array rates; the share is the share of arrays with
    a rate strictly above 0.015; sigma_empirical is the root mean square of z over arrays, inferences and
    groups; the error of a law is sigma_law / sigma_empirical - 1 (direct readout);
  - the laws of the measured model are MeasuredLaw(devices.hermes1, g_min 0.05, ...) with the law_rows and
    law_seed of E9's plan, which is what E11's build_laws evaluates for the main variant.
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
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
from numpy.polynomial.hermite_e import hermegauss  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import checksum, encodings  # noqa: E402
from pcm_drift.crossbar import CrossbarState, RefCell  # noqa: E402
from pcm_drift.devices import MODELS as DEVICES  # noqa: E402
from pcm_drift.drift_model import mu_nu  # noqa: E402
from pcm_drift.measured_model import MeasuredLaw  # noqa: E402
from pcm_drift.provenance import present_names, same_version  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_2_config import E32Config  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import E11Config  # noqa: E402
from E13_config import E13Config, MODELS as MODEL_NAMES, QUANTITIES, READOUTS, STRUCTURES  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E3_1_backtest_scale import bca_interval, build_array, percentile_interval  # noqa: E402
from E3_2_ratio_robustness import build_laws  # noqa: E402
import E9_measured_statistics as e9m  # noqa: E402
from E11_false_alarm_control import bca_p  # noqa: E402

# ----------------------------------------------------------------------------------------
# what the protocol fixes
# ----------------------------------------------------------------------------------------
R_, C_, M_, CC_ = 128, 128, 16, 1
K_ = C_ // M_
SIGMA_NU = 0.02
PROTOCOL = dict(m=16, c=1, sigma_nu=0.02, fpr0=0.01, seed_base=20261234, branch_cal=131, branch_eval=132,
                branch_bootstrap=133, n_gh_shared=40, n_gh_device=20, n_g_grid=401, law_seed=20261235,
                r0_e31_run="20261220_0404", r0_e11_run="20261220_1107")
PROTOCOL_FULL = dict(n_cal=500, n_eval=500, f_grid=[0.1, 0.2, 0.3, 0.5], n_rows_law=20000)
PROTOCOL_SMOKE = dict(n_cal=20, n_eval=12, f_grid=[0.3], n_rows_law=5000)
T_PROV_FULL = [float(10 ** k) for k in range(9)]
T_PROV_SMOKE = [1.0, 1e2, 1e4, 1e8]
T_HERM_FULL = [float(10 ** k) for k in range(7)]
T_HERM_SMOKE = [1.0, 1e2, 1e4, 1e6]
LEVEL = 0.95
SHARE_AT = 0.015
OUTPUTS = ("config.json", "fpr.csv", "contrasts.csv", "laws.csv", "calibration.csv")
CODE_UNDER_TEST = "experiments/E13/E13_correlated_deviations.py"
THIS_SCRIPT = "experiments/E13/independent/e13_check.py"
R0_E31 = "results/E3.1/{run}/counts/b_s0.02_m16_c1_ratio.npz"
R0_E32 = "results/E3.2/{run}/records/b_s0.02_m16_c1_ratio.npz"
R0_E32_RUN = "20261220_1145"
R0_E11 = "results/E11/{run}/records/hermes1.npz"
FPR_FIELDS = ["model", "structure", "quantity", "f", "n_cal", "n_eval", "readout", "law", "t_rel", "threshold",
              "fpr", "fpr_lo", "fpr_hi", "array_fpr_p50", "array_fpr_p90", "array_fpr_max",
              "share_arrays_above_0.015", "interval"]
CON_FIELDS = ["model", "structure", "quantity", "f", "n_cal", "n_eval", "readout", "t_rel", "with_covariance",
              "independent", "diff", "diff_lo", "diff_hi", "p_bca", "interval"]
LAW_FIELDS = ["model", "structure", "quantity", "f", "n_cal", "n_eval", "t_rel", "sigma_law_independent",
              "sigma_law_with_covariance", "term_row", "term_column", "term_array", "sigma_empirical_direct",
              "sigma_empirical_ratio", "error_independent", "error_with_covariance",
              "rho_with_covariance_direct", "rho_with_covariance_ratio"]
CAL_FIELDS = ["model", "structure", "quantity", "f", "n_cal", "n_eval", "theta0"]
BANDS = ("independent", "with_covariance")
INTERVAL_LABEL = "eval_only_threshold_fixed"

TOL_REC = 1e-12       # values recomputed from the records (relative)
TOL_SUM = 1e-10       # sums of z^2 (relative; other BLAS builds sum in another order)
TOL_LAW = 1e-8        # laws and terms (relative to the block's largest value)
TOL_CAL = 1e-12       # theta0 (relative)
TOL_BCA = 1e-9        # BCa endpoints and p values (absolute, rates are below 1)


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

    def _record(self, it, d, mine, ref, where, tol):
        it["n"] += d.size
        if d.size == 0:
            return
        nb = int(np.count_nonzero(d > tol))
        it["bad"] += nb
        k = int(np.argmax(d))
        if d[k] > it["dev"] or (nb and not it["where"]):
            it["dev"] = float(d[k])
            idx = np.unravel_index(k, np.shape(mine)) if np.size(mine) > 1 else ()
            it["where"] = f"{where} {tuple(int(i) for i in idx)}".strip()
            it["info"] = f"{np.ravel(mine)[k]:.12g} vs {np.ravel(ref)[k]:.12g}"

    def rel(self, name, mine, ref, tol, where=""):
        it = self._item(name, "rel", tol)
        if not self._shape_ok(it, mine, ref, where):
            return
        mine = np.atleast_1d(np.asarray(mine, dtype=float))
        ref = np.atleast_1d(np.asarray(ref, dtype=float))
        self._record(it, reldev(mine, ref).ravel(), mine, ref, where, tol)

    def scaled(self, name, mine, ref, tol, where="", scale=None):
        """max |mine - ref| / scale over the block (scale: max |ref| and |mine| unless given)."""
        it = self._item(name, "scaled", tol)
        if not self._shape_ok(it, mine, ref, where):
            return
        mine = np.atleast_1d(np.asarray(mine, dtype=float))
        ref = np.atleast_1d(np.asarray(ref, dtype=float))
        if scale is None:
            scale = float(max(np.max(np.abs(ref)), np.max(np.abs(mine)))) if ref.size else 1.0
        with np.errstate(invalid="ignore"):
            d = np.abs(mine - ref).ravel() / (scale if scale > 0 else 1.0)
        d = np.where(np.isnan(mine.ravel()) & np.isnan(ref.ravel()), 0.0, d)
        d = np.where(np.isnan(d), np.inf, d)
        self._record(it, d, mine, ref, where, tol)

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
                it["where"] = str(where)

    def count(self, name, n_bad, n, where=""):
        it = self._item(name, "flag")
        it["n"] += n
        it["bad"] += n_bad
        if n_bad and not it["where"]:
            it["where"] = str(where)

    def note(self, name, text):
        self._item(name, "note")["info"] = text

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
                val = f"{it['bad']} of {it['n']} differ, worst {it['dev']:.1e} (tol {it['tol']:.0e})"
            elif it["kind"] == "exact":
                val = f"{it['n'] - it['bad']} agree, {it['bad']} of {it['n']} differ" + (
                    f", worst |diff| {it['dev']:g}" if it["bad"] else "")
            else:
                val = f"{it['n'] - it['bad']} agree, {it['bad']} of {it['n']} differ"
            tail = ""
            if not ok:
                tail = f"  [worst at {it['where']}" + (f": {it['info']}" if it["info"] else "") + "]"
                if it["n"] == 0:
                    tail = "  [nothing compared]"
            out.append(f"{name:<{width}}  {val:<58} {'ok' if ok else 'DIFFER'}{tail}")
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


def jnorm(x):
    return json.loads(json.dumps(x))


def tag_of(model, structure, quantity, f):
    return f"{model}__baseline" if structure == "none" else f"{model}__{structure}__{quantity}__f{f:g}"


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
    """The decimal string s is v rounded to the digits it shows."""
    try:
        return abs(float(s) - v) <= _dec_tol(s)
    except (TypeError, ValueError):
        return False


def sig_close(s, v, digits=8):
    """The string s is v printed with `digits` significant digits."""
    try:
        return abs(float(s) - v) <= 0.5 * 10.0 ** (math.floor(math.log10(abs(v))) - digits + 1) * 1.0001 + 1e-300
    except (TypeError, ValueError, ValueError):
        return False


# ----------------------------------------------------------------------------------------
# the plan
# ----------------------------------------------------------------------------------------
class Sizes:
    """The configuration modules with the reductions of a smoke run, as the protocol states them."""

    def __init__(self, smoke):
        self.smoke = smoke
        self.cfg = E1Config()
        self.e3 = E3Config()
        self.e31, self.e32, self.e9, self.e11, self.e13 = E31Config(), E32Config(), E9Config(), E11Config(), E13Config()
        if smoke:
            self.e31 = dataclasses.replace(self.e31, n_mvm=300, n_boot=200)
            self.e32 = dataclasses.replace(self.e32, n_ref_mc=20000)
            self.e9 = dataclasses.replace(self.e9, n_mvm=300, n_boot=200, law_rows=40000)
            self.e11 = dataclasses.replace(self.e11, n_group_cal=300, n_ref_mc=20000, law_rows=40000)
            self.e13 = dataclasses.replace(self.e13, n_cal=20, n_eval=12, f_grid=(0.3,), n_rows_law=5000)
        self.t_prov = T_PROV_SMOKE if smoke else T_PROV_FULL
        self.t_herm = T_HERM_SMOKE if smoke else e9m.t_grid_of(DEVICES["hermes1"], self.e9)
        self.B = int(self.e31.n_boot)
        self.n_cal, self.n_eval = int(self.e13.n_cal), int(self.e13.n_eval)

    def configs(self):
        out = []
        for model in MODEL_NAMES:
            out.append((model, "none", "none", 0.0))
            for s in STRUCTURES:
                for q in QUANTITIES:
                    for f in self.e13.f_grid:
                        out.append((model, s, q, float(f)))
        return out


class Plan:
    def __init__(self, run):
        self.run = run
        self.cj = json.loads((run / "config.json").read_text(encoding="utf-8"))
        self.raw = self.cj["plan"]
        self.smoke = bool(self.raw.get("smoke", self.cj.get("cli_args", {}).get("smoke", False)))
        self.S = Sizes(self.smoke)
        self.confs = [(str(a), str(b), str(c), float(d)) for a, b, c, d in self.raw["configurations"]]
        self.stamp = self.cj.get("runstamp", run.name)


def check_plan(chk, P):
    S = P.S
    got = P.raw
    chk.flag("plan: the run's smoke flag agrees with the runstamp and the command line",
             bool(P.cj.get("cli_args", {}).get("smoke")) == P.smoke == P.run.name.endswith("_smoke")
             and P.stamp == P.run.name, f"{P.stamp} {P.smoke}")
    chk.flag("plan: pcm_drift version", P.cj.get("pcm_drift_version") == pcm_drift.__version__,
             str(P.cj.get("pcm_drift_version")))
    reduced = []
    for key, mod in (("e31", S.e31), ("e32", S.e32), ("e9", S.e9), ("e11", S.e11), ("e13", S.e13)):
        ref = jnorm(dataclasses.asdict(mod))
        have = got.get(key, {})
        bad = sorted(k for k in set(ref) | set(have) if ref.get(k) != have.get(k))
        chk.count(f"plan: {key} of config.json equals its config module (smoke sizes as the protocol states)",
                  len(bad), len(set(ref) | set(have)), ", ".join(bad))
        base = jnorm(dataclasses.asdict(type(mod)()))
        reduced += [f"{key}.{k} {ref.get(k)}" for k in ref if base.get(k) != ref.get(k)]
    chk.flag("plan: config.json 'config' equals the E13 plan",
             jnorm(P.cj.get("config")) == jnorm(dataclasses.asdict(S.e13)))
    e13 = dataclasses.asdict(S.e13)
    bad = [k for k, v in PROTOCOL.items() if jnorm(e13.get(k)) != jnorm(v)]
    bad += [k for k, v in (PROTOCOL_SMOKE if P.smoke else PROTOCOL_FULL).items() if jnorm(e13.get(k)) != jnorm(v)]
    chk.count("plan: E13 values equal the constants of the protocol", len(bad), len(PROTOCOL) + 4, ", ".join(bad))
    chk.flag("plan: geometry R = C = 128, m = 16, K = 8", S.cfg.R == R_ and S.cfg.C == C_ and S.e9.R == R_
             and S.e9.C == C_ and S.e13.m == M_ and S.e13.c == CC_)
    chk.flag("plan: time grids (provisional 10^0 ... 10^8, measured 10^0 ... 10^6; the smoke grids as stated)",
             [float(t) for t in got.get("t_grid_provisional", [])] == S.t_prov
             and [float(t) for t in got.get("t_grid_measured", [])] == S.t_herm)
    chk.flag("plan: the configurations are 2 models x (baseline + structures x quantities x fractions)",
             P.confs == S.configs() and len(P.confs) == (14 if P.smoke else 50))
    chk.flag("plan: readouts, structures, quantities of E13_config",
             tuple(READOUTS) == ("ratio", "direct") and tuple(STRUCTURES) == ("row", "column", "array")
             and tuple(QUANTITIES) == ("nu", "prog") and tuple(MODEL_NAMES) == ("provisional", "hermes1"))
    chk.flag("plan: the plan's n_boot of E3.1 and E9 agree", S.e31.n_boot == S.e9.n_boot)
    if P.smoke:
        chk.note("(note) smoke run: reduced sizes", "; ".join(reduced))


def check_hashes(chk, P):
    """Every hashed input of the run, except the run code and this script, has the hash it had at the start."""
    rec = present_names(P.cj.get("input_sha256", {}))
    bad, n = [], 0
    for k, v in rec.items():
        if k in (CODE_UNDER_TEST, THIS_SCRIPT):
            continue
        n += 1
        if not same_version(REPO, k, v):
            bad.append(k)
    chk.count("files: hashed inputs of the run equal the files or a version of them in the history (the run code and this script excepted)",
              len(bad) + (0 if n else 1), max(n, 1), ", ".join(bad) or "none recorded")
    need = ("experiments/E13/E13_config.py", "experiments/E13/E13_protocol.md", "experiments/E3.1/E3_1_backtest_scale.py",
            "experiments/E3.2/E3_2_ratio_robustness.py", "experiments/E9/E9_measured_statistics.py",
            "experiments/E11/E11_false_alarm_control.py", "src/pcm_drift/encodings.py",
            "src/pcm_drift/measured_model.py")
    chk.count("files: the inputs used here are among the run's hashed inputs",
              sum(1 for k in need if k not in rec), len(need), ", ".join(k for k in need if k not in rec))
    chk.flag("files: the run code is among the run's hashed inputs", CODE_UNDER_TEST in rec)


class Files:
    """The CSV outputs and the partial files of one run."""

    def __init__(self, P):
        run = P.run
        self.missing = [n for n in OUTPUTS if not (run / n).exists()]
        self.raw = {n: (read_csv(run / f"{n}.csv") if (run / f"{n}.csv").exists() else [])
                    for n in ("fpr", "contrasts", "laws", "calibration")}
        self.partial, self.recfile = {}, {}
        self.miss_rec, self.miss_par = [], []
        for conf in P.confs:
            tag = tag_of(*conf)
            pj, rf = run / "partial" / f"{tag}.json", run / "records" / f"{tag}.npz"
            if pj.exists():
                self.partial[tag] = json.loads(pj.read_text(encoding="utf-8"))
            else:
                self.miss_par.append(tag)
            if rf.exists():
                self.recfile[tag] = rf
            else:
                self.miss_rec.append(tag)
        self.extra = []
        for sub, ext, have in (("partial", ".json", self.partial), ("records", ".npz", self.recfile)):
            d = run / sub
            if d.exists():
                self.extra += [f"{sub}/{x.name}" for x in d.iterdir() if x.suffix == ext and x.stem not in have]


def key_of(r, extra):
    return (r["model"], r["structure"], r["quantity"], float(r["f"])) + tuple(
        float(r[k]) if k == "t_rel" else r[k] for k in extra)


def check_files(chk, P, F):
    n_conf = len(P.confs)
    chk.count("files: config.json, fpr.csv, contrasts.csv, laws.csv and calibration.csv present",
              len(F.missing), len(OUTPUTS), ", ".join(F.missing))
    chk.count("files: records/<configuration>.npz present for every configuration", len(F.miss_rec), n_conf,
              ", ".join(F.miss_rec))
    chk.count("files: partial/<configuration>.json present for every configuration", len(F.miss_par), n_conf,
              ", ".join(F.miss_par))
    chk.count("files: no other record or partial files", len(F.extra), 1, ", ".join(F.extra))
    T = {"provisional": len(P.S.t_prov), "hermes1": len(P.S.t_herm)}
    want = {
        "fpr": {(m, s, q, f, ro, lw, float(t)) for m, s, q, f in P.confs for ro in READOUTS for lw in BANDS
                for t in (P.S.t_prov if m == "provisional" else P.S.t_herm)},
        "contrasts": {(m, s, q, f, ro, float(t)) for m, s, q, f in P.confs for ro in READOUTS
                      for t in (P.S.t_prov if m == "provisional" else P.S.t_herm)},
        "laws": {(m, s, q, f, float(t)) for m, s, q, f in P.confs
                 for t in (P.S.t_prov if m == "provisional" else P.S.t_herm)},
        "calibration": {(m, s, q, f) for m, s, q, f in P.confs},
    }
    extra = {"fpr": ("readout", "law", "t_rel"), "contrasts": ("readout", "t_rel"), "laws": ("t_rel",),
             "calibration": ()}
    fields = {"fpr": FPR_FIELDS, "contrasts": CON_FIELDS, "laws": LAW_FIELDS, "calibration": CAL_FIELDS}
    for name in want:
        rows = F.raw[name]
        keys = [key_of(r, extra[name]) for r in rows] if rows else []
        chk.flag(f"files: {name}.csv has the columns of the protocol's outputs",
                 bool(rows) and list(rows[0].keys()) == fields[name], str(list(rows[0].keys())) if rows else "empty")
        chk.flag(f"files: {name}.csv rows are exactly the plan's configurations x readouts x laws x t (no duplicate)",
                 len(keys) == len(set(keys)) and set(keys) == want[name], f"{len(keys)} rows, {len(want[name])} expected")
    chk.note("(note) rows expected", f"fpr {len(want['fpr'])}, contrasts {len(want['contrasts'])}, laws "
             f"{len(want['laws'])}, calibration {len(want['calibration'])}; time points {T}")
    # n_cal, n_eval and the interval label in every row
    bad = 0
    for name in ("fpr", "contrasts", "laws", "calibration"):
        for r in F.raw[name]:
            bad += int(int(float(r["n_cal"])) != P.S.n_cal or int(float(r["n_eval"])) != P.S.n_eval)
            if "interval" in r:
                bad += int(r["interval"] != INTERVAL_LABEL)
    chk.count("files: n_cal, n_eval and the interval label of every row", bad, sum(len(F.raw[n]) for n in F.raw))


def same_value(a, b):
    """CSV text a against a JSON value b."""
    if isinstance(b, bool) or isinstance(b, str):
        return str(b) == a
    if b is None:
        return a == ""
    try:
        return bool(reldev(float(a), float(b)) <= 1e-15)
    except ValueError:
        return False


def check_partial(chk, P, F):
    """partial/<configuration>.json rows equal the rows of the CSV files."""
    for conf in P.confs:
        tag = tag_of(*conf)
        pj = F.partial.get(tag)
        if pj is None:
            continue
        for name, jk, extra in (("fpr", "fpr", ("readout", "law", "t_rel")), ("contrasts", "contrasts",
                                                                              ("readout", "t_rel")),
                                ("laws", "laws", ("t_rel",)), ("calibration", "cal", ())):
            csv_rows = {key_of(r, extra): r for r in F.raw[name] if (r["model"], r["structure"], r["quantity"],
                                                                      float(r["f"])) == conf}
            js_rows = {key_of({k: str(v) for k, v in r.items()}, extra): r for r in pj.get(jk, [])}
            n_bad = 0
            if set(csv_rows) != set(js_rows):
                n_bad += abs(len(csv_rows) - len(js_rows)) + len(set(csv_rows) ^ set(js_rows))
            for k in set(csv_rows) & set(js_rows):
                r, j = csv_rows[k], js_rows[k]
                n_bad += sum(0 if same_value(r[c], j.get(c)) else 1 for c in r) + (0 if set(r) == set(j) else 1)
            chk.count(f"partial: rows of partial/<configuration>.json equal the rows of {name}.csv", n_bad,
                      max(len(csv_rows), 1), tag)
        ident = pj.get("ok", {}).get("identities") if isinstance(pj.get("ok"), dict) else pj.get("ok")
        chk.flag("partial: the identities flag of every partial file is true", ident is True, tag)


# ----------------------------------------------------------------------------------------
# the shared component and the arrays
# ----------------------------------------------------------------------------------------
def shared_draw(structure, quantity, kind, a, size_col):
    """The standard normal S of one array: R values for row, one per physical column for column, one for the array."""
    branch = PROTOCOL["branch_cal"] if kind == "cal" else PROTOCOL["branch_eval"]
    rng = np.random.default_rng(np.random.SeedSequence(
        [PROTOCOL["seed_base"], branch, a, STRUCTURES.index(structure), QUANTITIES.index(quantity)]))
    n = {"row": R_, "column": size_col, "array": 1}[structure]
    return rng.standard_normal(n)


def mix(z, s, f):
    """sqrt(1 - f) e + sqrt(f) S."""
    return math.sqrt(1.0 - f) * z + math.sqrt(f) * s


class ProvArray:
    def __init__(self, state, layout, X):
        self.state, self.layout, self.X = state, layout, X


class HermArray:
    def __init__(self, d, rr, ri):
        self.d, self.rr, self.ri = d, rr, ri


class ProvisionalModel:
    """Encoding b, sigma_nu = 0.02, m = 16, c = 1: E3.1's arrays with a shared part of one deviation."""

    name = "provisional"
    index = 0

    def __init__(self, S):
        self.S = S
        self.cfg, self.e3, self.e31 = S.cfg, S.e3, S.e31
        self.N = int(S.e31.n_mvm)
        self.t_grid = S.t_prov
        self.g_min = self.cfg.g_min
        self.si = self.e3.sigma_nu_grid.index(SIGMA_NU)
        self.mi = self.e3.m_grid.index(M_)
        self.ci = self.e3.c_grid.index(CC_)

    def base_array(self, kind, a):
        """E3.1's array through its own builder."""
        db, ib = ((self.e31.branch_cal_device, self.e31.branch_cal_inputs) if kind == "cal"
                  else (self.e31.branch_eval_device, self.e31.branch_eval_inputs))
        return build_array("b", SIGMA_NU, M_, CC_, a, db, ib, self.cfg, self.e3, self.N)

    def build(self, kind, a, fx=None):
        cfg, e3, e31 = self.cfg, self.e3, self.e31
        db, ib = ((e31.branch_cal_device, e31.branch_cal_inputs) if kind == "cal"
                  else (e31.branch_eval_device, e31.branch_eval_inputs))
        dev = np.random.default_rng(np.random.SeedSequence([e3.seed_base, db, a, 1, self.si, self.mi, self.ci]))
        W = np.clip(dev.normal(0.0, cfg.w_sigma, (cfg.R, cfg.C)), -1.0, 1.0)
        V = np.clip(CC_ * encodings._checksum_values(W, M_), -1.0, 1.0)
        K = V.shape[1]
        vals = np.concatenate([W, V], axis=1)
        s_d = cfg.g_max - cfg.g_min
        P = 2 * (cfg.C + K)
        target = np.empty((cfg.R, P))
        target[:, 0::2] = cfg.g_min + s_d * np.maximum(vals, 0.0)
        target[:, 1::2] = cfg.g_min + s_d * np.maximum(-vals, 0.0)
        # the builder's normals in its order: programming of the array, exponents of the array, the
        # reference cell's programming and its exponent
        z_prog = dev.standard_normal((cfg.R, P))
        z_nu = dev.standard_normal((cfg.R, P))
        zr_prog = float(dev.standard_normal())
        zr_nu = float(dev.standard_normal())
        if fx is not None:
            structure, quantity, f = fx
            Sd = shared_draw(structure, quantity, kind, a, P)
            if structure == "row":
                Sb = np.repeat(Sd[:, None], P, axis=1)
            elif structure == "column":
                Sb = np.repeat(Sd[None, :], cfg.R, axis=0)
            else:
                Sb = np.full((cfg.R, P), Sd[0])
            if quantity == "prog":
                z_prog = mix(z_prog, Sb, f)
                zr_prog = mix(zr_prog, Sd[0], f) if structure == "array" else zr_prog
            else:
                z_nu = mix(z_nu, Sb, f)
                zr_nu = mix(zr_nu, Sd[0], f) if structure == "array" else zr_nu
        g0 = np.maximum(target * (1.0 + cfg.sigma_p * z_prog), cfg.g0_floor)
        mu = mu_nu(g0, g_min=cfg.g_min, g_max=cfg.g_max, nu_hi=cfg.nu_hi, nu_lo=cfg.nu_lo)
        nu = np.clip(mu + SIGMA_NU * z_nu, cfg.nu_clip[0], cfg.nu_clip[1])
        gr = max(cfg.ref_g0 * (1.0 + cfg.sigma_p * zr_prog), cfg.g0_floor)
        mur = float(mu_nu(np.array(gr), g_min=cfg.g_min, g_max=cfg.g_max, nu_hi=cfg.nu_hi, nu_lo=cfg.nu_lo))
        nur = float(np.clip(mur + SIGMA_NU * zr_nu, cfg.nu_clip[0], cfg.nu_clip[1]))
        layout = encodings.ColumnLayout("b", cfg.R, cfg.C, M_, K, CC_ / M_, cfg.C + K,
                                        pos_cols=np.arange(0, P, 2), neg_cols=np.arange(1, P, 2))
        state = CrossbarState(g0=g0, nu=nu, ref_ratio=RefCell(g0=gr, nu=nur), W=W.copy())
        xin = np.random.default_rng(np.random.SeedSequence([e3.seed_base, ib, a]))
        return ProvArray(state, layout, xin.random((self.N, cfg.R)))

    def same_as_base(self, arr, kind, a):
        st, lay, X = self.base_array(kind, a)
        return (np.array_equal(arr.state.g0, st.g0) and np.array_equal(arr.state.nu, st.nu)
                and arr.state.ref_ratio.g0 == st.ref_ratio.g0 and arr.state.ref_ratio.nu == st.ref_ratio.nu
                and np.array_equal(arr.X, X) and arr.layout.lam == lay.lam)

    def residuals(self, arr, t_list):
        """[(direct z, ratio z)] at every t of the list, float32-rounded residuals as E3 stores them."""
        out = []
        for t in t_list:
            M, _ = encodings.effective_matrix(arr.state, arr.layout, float(t), False, self.cfg)
            r = checksum.residuals(arr.X @ M, arr.layout).astype(np.float32).astype(np.float64)
            s = encodings._ratio_scale(arr.state, float(t), True)
            out.append((r, s * r))
        return out

    # ---- the device mean over its own deviations, given the shared normal --------------------------
    def device_mean(self, quantity, f, t, grid, xs, xd, wd):
        cfg = self.cfg
        out = np.empty((len(xs), len(grid)))
        sa, sb = math.sqrt(1.0 - f), math.sqrt(f)
        for i, s in enumerate(xs):
            zp, zn = (sa * xd + sb * s, xd) if quantity == "prog" else (xd, sa * xd + sb * s)
            g0 = np.maximum(grid[:, None] * (1.0 + cfg.sigma_p * zp[None, :]), cfg.g0_floor)
            mu = mu_nu(g0, g_min=cfg.g_min, g_max=cfg.g_max, nu_hi=cfg.nu_hi, nu_lo=cfg.nu_lo)
            nu = np.clip(mu[:, :, None] + SIGMA_NU * zn[None, None, :], cfg.nu_clip[0], cfg.nu_clip[1])
            g = g0[:, :, None] * np.power(float(t), -nu)
            out[i] = np.einsum("p,gpn,n->g", wd, g, wd)
        return out

    def laws(self):
        """sigma_law (direct), rho of the direct and of the ratio readout, from E3.2's build_laws."""
        p = physics_params(self.cfg)
        lw = build_laws((SIGMA_NU, M_, CC_), self.e3, self.S.e32, p, self.t_grid)
        return (np.asarray(lw["sig_abs"]["band_direct"]), np.asarray(lw["base"]["band_direct"]),
                np.asarray(lw["base"]["band_ratio"]))


class MeasuredModel:
    """hermes1, g_min = 0.05, one read state per time point: E9's arrays with a shared part."""

    name = "hermes1"
    index = 1

    def __init__(self, S):
        self.S = S
        self.e9 = S.e9
        self.dev = DEVICES["hermes1"]
        self.g_min = 0.05
        self.N = int(S.e9.n_mvm)
        self.t_grid = S.t_herm

    def build(self, kind, a, fx=None):
        e9, dev, g_min, m, c = self.e9, self.dev, self.g_min, M_, CC_
        branch = e9.branch_cal if kind == "cal" else e9.branch_eval
        rd, rr, ri, rin = e9m.streams(e9, branch, m, c, a)
        R, C = e9.R, e9.C
        K = C // m
        W = np.clip(rd.normal(0.0, e9.w_sigma, (R, C)), -1.0, 1.0)
        U = np.clip((c / m) * W.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
        V = np.concatenate([W, U], axis=1)
        gt_p = g_min + (1.0 - g_min) * np.maximum(V, 0.0)
        gt_n = g_min + (1.0 - g_min) * np.maximum(-V, 0.0)
        xi_p, xi_n, ze_p, ze_n = rd.standard_normal((4, R, C + K))
        x_ref, z_ref = rd.standard_normal(2)
        if fx is not None:
            structure, quantity, f = fx
            L = C + K
            Sd = shared_draw(structure, quantity, kind, a, 2 * L)
            if structure == "row":
                Sp = Sn = np.repeat(Sd[:, None], L, axis=1)
            elif structure == "column":
                Sp = np.repeat(Sd[None, :L], R, axis=0)
                Sn = np.repeat(Sd[None, L:], R, axis=0)
            else:
                Sp = Sn = np.full((R, L), Sd[0])
            if quantity == "prog":
                xi_p, xi_n = mix(xi_p, Sp, f), mix(xi_n, Sn, f)
                x_ref = mix(x_ref, Sd[0], f) if structure == "array" else x_ref
            else:
                ze_p, ze_n = mix(ze_p, Sp, f), mix(ze_n, Sn, f)
                z_ref = mix(z_ref, Sd[0], f) if structure == "array" else z_ref
        d = {"gp": dev.program(gt_p, xi_p), "gn": dev.program(gt_n, xi_n),
             "nup": dev.drift_nu(gt_p, ze_p), "nun": dev.drift_nu(gt_n, ze_n),
             "gr": float(dev.program(np.array(e9.g_ref), x_ref)),
             "nur": float(dev.drift_nu(np.array(e9.g_ref), z_ref)),
             "X": rin.random((self.N, R))}
        return HermArray(d, rr, ri)

    def same_as_base(self, arr, kind, a):
        e9 = self.e9
        branch = e9.branch_cal if kind == "cal" else e9.branch_eval
        rd, rr, ri, rin = e9m.streams(e9, branch, M_, CC_, a)
        ref = e9m.build(e9, self.dev, self.g_min, M_, CC_, rd, rin, self.N)
        return all(np.array_equal(np.asarray(arr.d[k]), np.asarray(ref[k])) for k in ref) and set(ref) == set(arr.d)

    def residuals(self, arr, t_list):
        out, g0_read = [], None
        for ti, t in enumerate(t_list):
            res, g_read, _ = e9m.residuals_at(arr.d, self.dev, float(t), M_, CC_, self.e9, arr.rr, arr.ri)
            if ti == 0:
                g0_read = g_read
            r = res["per_time"]
            out.append((r, (g0_read / g_read) * r))
        return out

    def device_mean(self, quantity, f, t, grid, xs, xd, wd):
        dev = self.dev
        out = np.empty((len(xs), len(grid)))
        sa, sb = math.sqrt(1.0 - f), math.sqrt(f)
        sp = dev.sigma_prog(grid)
        mu, sd = dev.nu_params(grid)
        for i, s in enumerate(xs):
            zp, zn = (sa * xd + sb * s, xd) if quantity == "prog" else (xd, sa * xd + sb * s)
            gp = np.maximum(grid[:, None] + sp[:, None] * zp[None, :], 0.0)
            nu = np.abs(mu[:, None] + sd[:, None] * zn[None, :])
            if float(t) <= 1.0:
                g = np.broadcast_to(gp[:, :, None], (len(grid), len(xd), len(xd)))
            else:
                g = gp[:, :, None] * np.power(float(t), -nu[:, None, :])
            out[i] = np.einsum("p,gpn,n->g", wd, g, wd)
        return out

    def laws(self):
        e9 = self.e9
        law = MeasuredLaw(self.dev, self.g_min, e9.w_sigma, e9.R, e9.g_ref, e9.law_rows, e9.law_seed,
                          read_noise=True)
        sd = law.sigma_r(M_, CC_, self.t_grid, False)
        sr = law.sigma_r(M_, CC_, self.t_grid, True)
        return np.asarray(sd), sd / sd[0], sr / sr[0]


# ----------------------------------------------------------------------------------------
# the covariance terms and the laws with the term
# ----------------------------------------------------------------------------------------
def gauss_hermite(n):
    x, w = hermegauss(n)
    return x, w / w.sum()


class Laws:
    """sigma_law, rho and the covariance terms of one model; the laws with the term of a configuration."""

    def __init__(self, model, S):
        self.model, self.S = model, S
        self.T = len(model.t_grid)
        self.sigma, self.rho_dir, self.rho_ratio = model.laws()
        self.xs, self.ws = gauss_hermite(PROTOCOL["n_gh_shared"])
        self.xd, self.wd = gauss_hermite(PROTOCOL["n_gh_device"])
        self.grid = np.linspace(model.g_min, 1.0, PROTOCOL["n_g_grid"])
        rng = np.random.default_rng(np.random.SeedSequence([PROTOCOL["law_seed"], model.index]))
        n = int(S.e13.n_rows_law)
        w = np.clip(rng.normal(0.0, 0.5, (n, M_)), -1.0, 1.0)
        u = np.clip((CC_ / M_) * w.sum(axis=1), -1.0, 1.0)
        s_d = 1.0 - model.g_min

        def locate(target):
            idx = np.clip(np.searchsorted(self.grid, target, side="right") - 1, 0, len(self.grid) - 2)
            fr = (target - self.grid[idx]) / (self.grid[idx + 1] - self.grid[idx])
            return idx, fr

        self.rows = {"up": locate(model.g_min + s_d * np.maximum(u, 0.0)),
                     "un": locate(model.g_min + s_d * np.maximum(-u, 0.0)),
                     "wp": locate(model.g_min + s_d * np.maximum(w, 0.0)),
                     "wn": locate(model.g_min + s_d * np.maximum(-w, 0.0))}
        self.n_rows = n
        self._terms = {}

    def var_s(self, x):
        """Variance over the shared nodes (axis 0) with the normalised weights."""
        m1 = np.tensordot(self.ws, x, axes=(0, 0))
        return np.tensordot(self.ws, (x - m1) ** 2, axes=(0, 0))

    def terms_at(self, mS, chunk=1000):
        """C_row, C_col, C_arr from m_d(S) on the target grid, mS of shape (nodes, grid)."""
        lam = CC_ / M_
        n = self.n_rows

        def at(key, sl):
            idx, fr = self.rows[key]
            idx, fr = idx[sl], fr[sl]
            return mS[:, idx] * (1.0 - fr) + mS[:, idx + 1] * fr

        acc_row = 0.0
        sums = {k: np.zeros(mS.shape[0]) for k in ("up", "un", "wp", "wn")}
        for a0 in range(0, n, chunk):
            sl = slice(a0, min(a0 + chunk, n))
            up, un, wp, wn = at("up", sl), at("un", sl), at("wp", sl), at("wn", sl)
            A = (up - un) - lam * (wp - wn).sum(axis=2)
            ind = self.var_s(up) + self.var_s(un) + lam ** 2 * (self.var_s(wp) + self.var_s(wn)).sum(axis=1)
            acc_row += float(np.sum(self.var_s(A) - ind))
            for k, x in (("up", up), ("un", un)):
                sums[k] += x.sum(axis=1)
            for k, x in (("wp", wp), ("wn", wn)):
                sums[k] += x.sum(axis=(1, 2))
        c_row = acc_row / n
        Mup, Mun = sums["up"] / n, sums["un"] / n
        Mwp, Mwn = sums["wp"] / (n * M_), sums["wn"] / (n * M_)
        v = lambda x: float(self.var_s(x[:, None])[0])  # noqa: E731
        c_col = v(Mup) + v(Mun) + lam ** 2 * M_ * (v(Mwp) + v(Mwn))
        c_arr = v((Mup - Mun) - lam * M_ * (Mwp - Mwn))
        return c_row, c_col, c_arr

    def terms(self, quantity, f):
        """(C_row, C_col, C_arr) at every t."""
        key = (quantity, float(f))
        if key not in self._terms:
            if f == 0.0:
                self._terms[key] = np.zeros((3, self.T))
            else:
                out = np.empty((3, self.T))
                for ti, t in enumerate(self.model.t_grid):
                    mS = self.model.device_mean(quantity, f, t, self.grid, self.xs, self.xd, self.wd)
                    out[:, ti] = self.terms_at(mS)
                self._terms[key] = out
        return self._terms[key]

    def with_term(self, structure, quantity, f):
        """sigma_r, rho (direct), rho (ratio) of the law with the covariance term, and the three terms."""
        Cr, Cc, Ca = self.terms(quantity, f)
        add = np.zeros(self.T)
        if structure in ("row", "array"):
            add = add + (R_ / 3.0) * Cr
        if structure == "column":
            add = add + (R_ * (R_ - 1) / 4.0) * Cc
        if structure == "array":
            add = add + (R_ * (R_ - 1) / 4.0) * Ca
        sig_r = np.sqrt(self.sigma ** 2 + add)
        rho_d = sig_r / sig_r[0]
        kappa = sig_r / self.sigma
        rho_r = self.rho_ratio if (structure == "array" and quantity == "nu") else self.rho_ratio * kappa / kappa[0]
        return sig_r, rho_d, rho_r, (Cr, Cc, Ca)

    def bands(self, theta0, structure, quantity, f):
        """thresholds[band][readout] at every t."""
        sig_r, rho_d, rho_r, _ = self.with_term(structure, quantity, f)
        return {"independent": {"direct": theta0 * self.rho_dir, "ratio": theta0 * self.rho_ratio},
                "with_covariance": {"direct": theta0 * rho_d, "ratio": theta0 * rho_r}}


# ----------------------------------------------------------------------------------------
# calibration and counts
# ----------------------------------------------------------------------------------------
def calibrate(model, fx, n_cal, first=None):
    """theta0: the (1 - FPR0) quantile of |z| at t0 over the calibration arrays 0 ... n_cal - 1."""
    pool = []
    for a in range(n_cal if first is None else first):
        arr = model.build("cal", a, fx)
        r, _ = model.residuals(arr, model.t_grid[:1])[0]
        pool.append(np.abs(r).ravel())
    return float(np.quantile(np.concatenate(pool), 1.0 - PROTOCOL["fpr0"]))


def eval_counts(model, fx, th, n_sub):
    """Counts (n_sub, T, K) per band and readout, sums of z^2 (n_sub, T) per readout, for evaluation arrays."""
    T, K = len(model.t_grid), K_
    cnt = {(b, ro): np.zeros((n_sub, T, K), np.int64) for b in BANDS for ro in READOUTS}
    s2 = {ro: np.zeros((n_sub, T)) for ro in READOUTS}
    for a in range(n_sub):
        arr = model.build("eval", a, fx)
        res = model.residuals(arr, model.t_grid)
        for ti in range(T):
            z = {"direct": res[ti][0], "ratio": res[ti][1]}
            for ro in READOUTS:
                s2[ro][a, ti] = float((z[ro] ** 2).sum())
                for b in BANDS:
                    cnt[(b, ro)][a, ti] = (np.abs(z[ro]) > th[b][ro][ti]).sum(axis=0)
    return cnt, s2


# ----------------------------------------------------------------------------------------
# rows of the CSV files from the records
# ----------------------------------------------------------------------------------------
def boot_weights(index, n, B):
    g = np.random.default_rng(np.random.SeedSequence([PROTOCOL["seed_base"], PROTOCOL["branch_bootstrap"], index]))
    return np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float64)


def rows_from_records(Z, conf, th, we, N, n_eval, n_cal, laws_cfg, t_grid):
    """Expected rows of fpr.csv, contrasts.csv and laws.csv from the stored counts (the thresholds from the
    given band thresholds, the laws from the given tuple)."""
    model, structure, quantity, f = conf
    K = K_
    base = dict(model=model, structure=structure, quantity=quantity, f=f, n_cal=n_cal, n_eval=n_eval)
    fpr, con, law = [], [], []
    ex, est, boot, pa = {}, {}, {}, {}
    for b in BANDS:
        for ro in READOUTS:
            e = Z[f"{b}__{ro}__cnt"].astype(np.float64).sum(axis=2)       # (n_eval, T)
            ex[(b, ro)] = e
            est[(b, ro)] = e.sum(axis=0) / (n_eval * N * K)
            boot[(b, ro)] = (we @ e) / (we.sum(axis=1)[:, None] * N * K)
            pa[(b, ro)] = e / (N * K)
    for ro in READOUTS:
        for b in BANDS:
            for ti, t in enumerate(t_grid):
                lo, hi = percentile_interval(boot[(b, ro)][:, ti], LEVEL)
                p = pa[(b, ro)][:, ti]
                fpr.append(dict(base, readout=ro, law=b, t_rel=t, threshold=th[b][ro][ti],
                                fpr=est[(b, ro)][ti], fpr_lo=lo, fpr_hi=hi,
                                array_fpr_p50=float(np.percentile(p, 50)), array_fpr_p90=float(np.percentile(p, 90)),
                                array_fpr_max=float(p.max()), **{"share_arrays_above_0.015": float(np.mean(p > SHARE_AT))},
                                interval=INTERVAL_LABEL))
    for ro in READOUTS:
        for ti, t in enumerate(t_grid):
            ew, ei = ex[("with_covariance", ro)][:, ti], ex[("independent", ro)][:, ti]
            diff = est[("with_covariance", ro)][ti] - est[("independent", ro)][ti]
            bd = boot[("with_covariance", ro)][:, ti] - boot[("independent", ro)][:, ti]
            jk = ((ew.sum() - ew) - (ei.sum() - ei)) / ((n_eval - 1) * N * K)
            lo, hi = bca_interval(bd, diff, [jk], LEVEL)
            pv = bca_p(bd, diff, [jk])
            con.append(dict(base, readout=ro, t_rel=t, with_covariance=est[("with_covariance", ro)][ti],
                            independent=est[("independent", ro)][ti], diff=diff, diff_lo=lo, diff_hi=hi,
                            p_bca=pv, interval=INTERVAL_LABEL))
    sig_i, sig_c, terms, rho_c_d, rho_c_r = laws_cfg
    sums = {ro: Z[f"sum_z2__{ro}"].astype(np.float64).sum(axis=0) for ro in READOUTS}
    for ti, t in enumerate(t_grid):
        emp = {ro: math.sqrt(sums[ro][ti] / (n_eval * N * K)) for ro in READOUTS}
        law.append(dict(base, t_rel=t, sigma_law_independent=sig_i[ti], sigma_law_with_covariance=sig_c[ti],
                        term_row=terms[0][ti], term_column=terms[1][ti], term_array=terms[2][ti],
                        sigma_empirical_direct=emp["direct"], sigma_empirical_ratio=emp["ratio"],
                        error_independent=sig_i[ti] / emp["direct"] - 1.0,
                        error_with_covariance=sig_c[ti] / emp["direct"] - 1.0,
                        rho_with_covariance_direct=rho_c_d[ti], rho_with_covariance_ratio=rho_c_r[ti]))
    return fpr, con, law


def compare_rows(chk, label, mine, csv_rows, extra, tol_rel, where_tag=""):
    """Every numeric field of the rebuilt rows against the CSV rows with the same key. The covariance terms
    are compared against the largest term of the configuration (they vanish at t0 up to rounding)."""
    have = {key_of(r, extra): r for r in csv_rows}
    scale = {col: max([abs(float(r[col])) for r in mine] + [1e-300]) for col in
             ("term_row", "term_column", "term_array") if mine and col in mine[0]}
    for r in mine:
        k = key_of({kk: str(v) for kk, v in r.items()}, extra)
        c = have.get(k)
        if c is None:
            chk.flag(f"{label}: every row present", False, f"{where_tag} {k}")
            continue
        for col, v in r.items():
            if col in ("model", "structure", "quantity", "interval", "law", "readout"):
                chk.flag(f"{label}: text fields (labels) equal", str(c.get(col)) == str(v), f"{where_tag} {k} {col}")
                continue
            cv = fnum(c[col])
            if col in ("diff_lo", "diff_hi", "p_bca"):
                chk.scaled(f"{label}: {col}", [v], [cv], TOL_BCA, f"{where_tag} {k}", scale=1.0)
            elif col in scale:
                chk.scaled(f"{label}: {col}", [v], [cv], TOL_LAW, f"{where_tag} {k}", scale=scale[col])
            elif col in ("n_cal", "n_eval", "f", "t_rel", "fpr", "fpr_lo", "fpr_hi", "with_covariance", "independent",
                         "diff", "array_fpr_p50", "array_fpr_p90", "array_fpr_max", "share_arrays_above_0.015"):
                chk.rel(f"{label}: {col}", [float(v)], [cv], TOL_REC, f"{where_tag} {k}")
            else:
                chk.rel(f"{label}: {col}", [float(v)], [cv], tol_rel, f"{where_tag} {k}")


# ----------------------------------------------------------------------------------------
# R0
# ----------------------------------------------------------------------------------------
def r0_compare(chk, P, Zs):
    """Baselines against the pinned E3.1, E3.2 and E11 records (arrays 0 ... 499)."""
    ok = True
    prov, herm = Zs.get("provisional"), Zs.get("hermes1")
    n_cmp = 0
    specs = []
    if prov is not None:
        specs += [("E3.1 ratio", prov, "independent", "ratio",
                   REPO / R0_E31.format(run=P.S.e13.r0_e31_run), "cnt", "theta0"),
                  ("E3.2 direct", prov, "independent", "direct",
                   REPO / R0_E32.format(run=R0_E32_RUN), "band_direct__cnt", "band_direct__theta")]
    if herm is not None:
        for ro in READOUTS:
            specs.append((f"E11 {ro}", herm, "independent", ro, REPO / R0_E11.format(run=P.S.e13.r0_e11_run),
                          f"per_time__band_{ro}__cnt", f"per_time__band_{ro}__theta"))
    for name, Z, band, ro, f, ck, tk in specs:
        if not f.exists():
            chk.flag("R0: the pinned reference records are present", False, relpath(f))
            ok = False
            continue
        with np.load(f) as R:
            ref = R[ck]
            mine = Z[f"{band}__{ro}__cnt"]
            n = mine.shape[0]
            same = ref.shape[1:] == mine.shape[1:] and bool(np.array_equal(ref[:n], mine))
            ok &= same
            n_cmp += 1
            chk.exact(f"R0: baseline counts per array, group and t equal {name} (arrays 0 ... {n - 1})",
                      mine, ref[:n] if ref.shape[1:] == mine.shape[1:] else np.full(mine.shape, -1), name)
            chk.rel(f"R0: baseline theta0 equals {name}", [float(Z["theta0"])], [float(R[tk])], TOL_CAL, name)
    chk.note("(note) R0 against the pinned records", f"{n_cmp} count comparisons")
    return ok and n_cmp > 0


# ----------------------------------------------------------------------------------------
# the run log
# ----------------------------------------------------------------------------------------
def find_log(run, stamp):
    return run.resolve().parents[2] / "logs" / "E13" / f"E13_{stamp}.log"


def check_log(chk, P, F, calc, r1_ok, r0_ok, log_path):
    if not log_path.exists():
        chk.flag("log: the run log is present", False, relpath(log_path))
        return
    chk.note("(note) run log", relpath(log_path))
    lines = [ln.split(" INFO ", 1)[1] if " INFO " in ln else ln
             for ln in log_path.read_text(encoding="utf-8").splitlines()]
    n_conf = len(P.confs)
    chk.flag("log: starting line (runstamp, smoke flag, number of configurations)",
             any(ln.startswith(f"E13 run {P.stamp} starting (smoke={P.smoke}, {n_conf} configurations)")
                 for ln in lines), "missing")
    rx = re.compile(r"^config (\S+): theta0 (\S+); false-alarm rate at t/t0 (\S+), ratio / direct: independent law "
                    r"(\S+) / (\S+), with the covariance term (\S+) / (\S+); law error at the last t, independent "
                    r"(\S+), with the term (\S+); [\d.]+ s$")
    seen = {}
    for ln in lines:
        m = rx.match(ln)
        if m:
            seen[m.group(1)] = m
    chk.flag("log: one configuration line for every configuration", set(seen) == {tag_of(*c) for c in P.confs},
             f"{len(seen)} of {n_conf}")
    fp = {(r["model"], r["structure"], r["quantity"], float(r["f"]), r["readout"], r["law"], float(r["t_rel"])): r
          for r in F.raw["fpr"]}
    lw = {(r["model"], r["structure"], r["quantity"], float(r["f"]), float(r["t_rel"])): r for r in F.raw["laws"]}
    cal = {(r["model"], r["structure"], r["quantity"], float(r["f"])): r for r in F.raw["calibration"]}
    for conf in P.confs:
        tag = tag_of(*conf)
        m = seen.get(tag)
        if m is None:
            continue
        t_last = (P.S.t_prov if conf[0] == "provisional" else P.S.t_herm)[-1]
        g = m.groups()
        ok = sig_close(g[1], fnum(cal[conf]["theta0"]), 8)
        ok &= float(g[2]) == t_last
        vals = [fnum(fp[conf + (ro, b, t_last)]["fpr"]) for b in BANDS for ro in READOUTS]
        # printed order: independent ratio / direct, with the term ratio / direct
        ok &= all(num_close(s, v) for s, v in zip(g[3:7], vals))
        ok &= num_close(g[7], fnum(lw[conf + (t_last,)]["error_independent"]))
        ok &= num_close(g[8], fnum(lw[conf + (t_last,)]["error_with_covariance"]))
        chk.flag("log: configuration lines (theta0, rates at the last t, law errors at the last t)", ok, tag)
    sizes = [ln for ln in lines if ln.startswith("written: ")]
    exp = (f"written: fpr.csv ({len(F.raw['fpr'])} rows), contrasts.csv ({len(F.raw['contrasts'])}), laws.csv "
           f"({len(F.raw['laws'])}), calibration.csv ({len(F.raw['calibration'])})")
    chk.flag("log: sizes of the files written", len(sizes) == 1 and sizes[0] == exp, sizes[0] if sizes else "missing")
    for model in MODEL_NAMES:
        e_i = [abs(fnum(r["error_independent"])) for r in F.raw["laws"] if r["model"] == model]
        e_c = [abs(fnum(r["error_with_covariance"])) for r in F.raw["laws"] if r["model"] == model]
        rx2 = re.compile(rf"^laws, {model} model: largest \|error\| of the independent law (\S+), of the law with "
                         rf"the covariance term (\S+) \(direct readout, every configuration and t\)$")
        got = [rx2.match(ln) for ln in lines if rx2.match(ln)]
        chk.flag("log: the laws lines (largest |error| over configurations and t, three decimals)",
                 len(got) == 1 and num_close(got[0].group(1), max(e_i)) and num_close(got[0].group(2), max(e_c)),
                 f"{model}: {got[0].groups() if got else 'missing'} vs {max(e_i):.3f} {max(e_c):.3f}")
    st = {k: None for k in ("R1", "R0", "R4", "done")}
    for ln in lines:
        for k, pre in (("R1", "R1 "), ("R0", "R0 "), ("R4", "R4 "), ("done", f"E13 run {P.stamp} complete")):
            if ln.startswith(pre):
                st[k] = ln
    chk.flag("log: R1 statement agrees with the records", st["R1"] is not None and st["R1"].endswith("PASS") == r1_ok,
             str(st["R1"]))
    if P.smoke:
        chk.flag("log: R0 stated as not applicable to a smoke run", st["R0"] is not None and "not applicable" in st["R0"],
                 str(st["R0"]))
    else:
        chk.flag("log: R0 statement agrees with this check", st["R0"] is not None
                 and st["R0"].rstrip().endswith("PASS") == bool(r0_ok), str(st["R0"]))
    chk.flag("log: R4 statement PASS", st["R4"] is not None and st["R4"].rstrip().endswith("PASS"), str(st["R4"]))
    chk.flag("log: the run completed", st["done"] is not None, "no completion line")


# ----------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Independent check of one E13 run")
    ap.add_argument("--run", required=True, help="results/E13/<runstamp>")
    ap.add_argument("--n-eval", type=int, default=None,
                    help="evaluation arrays rebuilt per configuration (default: every array of a smoke run, else 20)")
    ap.add_argument("--cal", choices=("all", "subset"), default=None,
                    help="all: theta0 of every configuration from every calibration array (default for a smoke "
                         "run); subset: see the docstring (default for a full run)")
    ap.add_argument("--log", default=None, help="run log (default logs/E13/E13_<runstamp>.log)")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    out_lines = []

    def say(s, keep=False):
        print(s, flush=True)
        if keep:
            out_lines.append(s)

    t_start = time.perf_counter()
    say(f"# E13 independent check of {relpath(run)}", keep=True)
    chk = Checker()
    P = Plan(run)
    S = P.S
    cal_mode = args.cal or ("all" if P.smoke else "subset")
    n_sub_req = args.n_eval if args.n_eval is not None else (S.n_eval if P.smoke else 20)
    n_sub = max(1, min(n_sub_req, S.n_eval))
    check_plan(chk, P)
    check_hashes(chk, P)
    F = Files(P)
    check_files(chk, P, F)
    check_partial(chk, P, F)

    models = {"provisional": ProvisionalModel(S), "hermes1": MeasuredModel(S)}
    laws = {}
    for name, mdl in models.items():
        t0 = time.perf_counter()
        laws[name] = Laws(mdl, S)
        say(f"# {name}: laws built ({time.perf_counter() - t0:.1f} s)")
    # 2: arrays with f = 0
    for name, mdl in models.items():
        n_arr = min(3, S.n_cal, S.n_eval)
        for kind in ("cal", "eval"):
            for a in range(n_arr):
                chk.flag("arrays: with f = 0 and no shared component the rebuilt arrays equal E3.1's build_array / "
                         "E9's build bit for bit", mdl.same_as_base(mdl.build(kind, a, None), kind, a),
                         f"{name} {kind} {a}")
                for s in STRUCTURES:
                    for q in QUANTITIES:
                        chk.flag("arrays: with f = 0 every structure and quantity gives the baseline arrays",
                                 mdl.same_as_base(mdl.build(kind, a, (s, q, 0.0)), kind, a), f"{name} {kind} {a} {s} {q}")
    chk.note("(note) arrays compared with the E3.1 / E9 builders", "calibration and evaluation arrays 0 ... 2")
    # 3-6, configuration by configuration
    we = {name: boot_weights(models[name].index, S.n_eval, S.B) for name in models}
    theta_base, Zs, r1_ok = {}, {}, True
    f_first = min(S.e13.f_grid)
    cal_vals = {}
    notes_cal = []
    for conf in P.confs:
        model, structure, quantity, f = conf
        tag = tag_of(*conf)
        mdl, lw = models[model], laws[model]
        if tag not in F.recfile:
            continue
        say(f"# {tag}")
        tcf = time.perf_counter()
        Z = np.load(F.recfile[tag])
        t_grid = mdl.t_grid
        T = len(t_grid)
        fx = None if structure == "none" else (structure, quantity, f)
        # records: shapes, grid
        chk.exact("records: t_rel of every record equals the time grid", Z["t_rel"], np.asarray(t_grid), tag)
        shape_ok = all(Z[f"{b}__{ro}__cnt"].shape == (S.n_eval, T, K_) for b in BANDS for ro in READOUTS) and all(
            Z[f"sum_z2__{ro}"].shape == (S.n_eval, T) for ro in READOUTS)
        chk.flag("records: shapes (arrays, t, groups) of the counts and the sums of z^2", shape_ok, tag)
        if not shape_ok:
            continue
        rng_ok = all(int(Z[f"{b}__{ro}__cnt"].min()) >= 0 and int(Z[f"{b}__{ro}__cnt"].max()) <= mdl.N
                     for b in BANDS for ro in READOUTS)
        chk.flag("records: every count between 0 and N", rng_ok, tag)
        # 4: calibration
        theta_rec = float(Z["theta0"])
        full = cal_mode == "all" or structure == "none" or quantity == "prog" or f == f_first
        if full:
            theta = calibrate(mdl, fx, S.n_cal)
            how = "all calibration arrays"
        else:
            theta = theta_base[model]
            how = "the baseline's value (the residual at t0 does not contain the exponent)"
        if structure == "none":
            theta_base[model] = theta
        chk.rel("calibration: theta0 (rebuilt, or the baseline's for an exponent that is not in the t0 residual) "
                "equals the record", [theta], [theta_rec], TOL_CAL, tag)
        cal_vals[tag] = (theta, how)
        row = [r for r in F.raw["calibration"] if (r["model"], r["structure"], r["quantity"], float(r["f"])) == conf]
        if row:
            chk.rel("calibration: calibration.csv theta0 equals the record", [fnum(row[0]["theta0"])], [theta_rec],
                    TOL_REC, tag)
        pj = F.partial.get(tag)
        if pj and pj.get("cal"):
            chk.rel("calibration: the partial file's theta0 equals the record", [float(pj["cal"][0]["theta0"])],
                    [theta_rec], TOL_REC, tag)
        # 3: laws and terms
        sig_r, rho_d, rho_r, (Cr, Cc, Ca) = lw.with_term(structure if structure != "none" else "row",
                                                          quantity if quantity != "none" else "nu",
                                                          f if structure != "none" else 0.0)
        chk.exact("laws: t_rel of the law", np.asarray(t_grid), Z["t_rel"], tag)
        chk.scaled("laws: sigma_law_independent equals build_laws (E3.2) / MeasuredLaw", lw.sigma,
                   Z["sigma_law_independent"], TOL_LAW, tag)
        chk.scaled("laws: sigma_law_with_covariance (protocol's variance with the term)", sig_r,
                   Z["sigma_law_with_covariance"], TOL_LAW, tag)
        for nm, mine in (("term_row", Cr), ("term_column", Cc), ("term_array", Ca)):
            chk.scaled(f"laws: {nm} (Gauss-Hermite, 401 targets, Monte Carlo rows)", mine, Z[nm], TOL_LAW, tag)
        # counts of the rebuilt evaluation arrays
        th_bands = lw.bands(theta_rec, structure if structure != "none" else "row",
                            quantity if quantity != "none" else "nu", f if structure != "none" else 0.0)
        cnt, s2 = eval_counts(mdl, fx, th_bands, n_sub)
        for b in BANDS:
            for ro in READOUTS:
                chk.exact(f"counts: per array, t and group of the {b} band, {ro} readout (rebuilt arrays)",
                          cnt[(b, ro)], Z[f"{b}__{ro}__cnt"][:n_sub], tag)
        for ro in READOUTS:
            chk.rel(f"counts: sums of z^2, {ro} readout (rebuilt arrays)", s2[ro], Z[f"sum_z2__{ro}"][:n_sub],
                    TOL_SUM, tag)
        # 6: rows of the CSV files from the records
        sig_i = lw.sigma
        laws_cfg = (sig_i, sig_r, (Cr, Cc, Ca), rho_d, rho_r)
        fpr, con, law = rows_from_records(Z, conf, th_bands, we[model], mdl.N, S.n_eval, S.n_cal, laws_cfg, t_grid)
        compare_rows(chk, "fpr.csv", fpr, F.raw["fpr"], ("readout", "law", "t_rel"), TOL_LAW, where_tag=tag)
        compare_rows(chk, "contrasts.csv", con, F.raw["contrasts"], ("readout", "t_rel"), TOL_LAW, where_tag=tag)
        compare_rows(chk, "laws.csv", law, F.raw["laws"], ("t_rel",), TOL_LAW, where_tag=tag)
        # 7: R1
        same_t0 = all(np.array_equal(Z[f"independent__{ro}__cnt"][:, 0], Z[f"with_covariance__{ro}__cnt"][:, 0])
                      for ro in READOUTS)
        same_f0 = structure != "none" or all(
            np.array_equal(Z[f"independent__{ro}__cnt"], Z[f"with_covariance__{ro}__cnt"]) for ro in READOUTS)
        r1_ok &= bool(same_t0 and same_f0)
        chk.flag("R1: at t0 the two bands give the same counts in every configuration", same_t0, tag)
        if structure == "none":
            chk.flag("R1: with f = 0 the two bands give the same counts at every t", same_f0, tag)
        if structure == "none":
            Zs[model] = {k: Z[k] for k in Z.files}
        say(f"#   {tag} checked in {time.perf_counter() - tcf:.1f} s")
    if cal_vals:
        by = {}
        for tag, (th, how) in cal_vals.items():
            by.setdefault(how, []).append(tag)
        notes_cal = [f"{len(v)} configurations: {k}" for k, v in by.items()]
    chk.note("(note) theta0 rebuilt from", "; ".join(notes_cal) + f" (--cal {cal_mode})")
    chk.note("(note) evaluation arrays rebuilt at every t", f"{n_sub} of {S.n_eval} per configuration "
             f"(N = {models['provisional'].N} inferences, bootstrap replicates B = {S.B})")
    # R0
    r0_ok = None
    if P.smoke:
        chk.note("(note) R0 against E3.1, E3.2 and E11", "not applicable to a smoke run (other sizes)")
    else:
        r0_ok = r0_compare(chk, P, Zs)
    log_path = Path(args.log).resolve() if args.log else find_log(run, P.stamp)
    check_log(chk, P, F, None, r1_ok, r0_ok, log_path)
    chk.note("(note) time", f"{time.perf_counter() - t_start:.0f} s")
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
