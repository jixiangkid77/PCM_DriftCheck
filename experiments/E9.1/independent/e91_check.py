#!/usr/bin/env python3
"""E9.1 check R3 (also E5.1 part B): an independent check of one run directory.

Written from experiments/E9.1/E9_1_protocol.md and the part B of experiments/E5.1/E5_1_protocol.md, the plans
(experiments/E9.1/E9_1_config.py, E5_1_config.py, E9_config.py, E3_1_config.py, E3_config.py, E1_config.py and the
run's config.json) and the reference modules the protocols name for the arrays and laws: the draws and arrays of
experiments/E9/E9_measured_statistics.py (streams, build, group_defect, t_grid_of), the device models of
src/pcm_drift/devices.py, the variance law of src/pcm_drift/measured_model.py, the arrays of
experiments/E3.1/E3_1_backtest_scale.py (build_array) with pcm_drift.encodings, checksum and drift_model, and the
provisional law pcm_drift.model.r_moments with E3_validity_domain_scan.physics_params. The E9.1 and E5.1
experiment code is neither read nor imported. The kind of run (E9.1, or E5.1 part B on the provisional
statistics) is taken from config.json; part A of E5.1 (table.csv) is not checked here.

Checks (every size is read from the run's plan; a smoke run is checked at its own sizes):
  1  plan and files: the plan of config.json against E9_1_config / E5_1_config / E9_config / E3_1_config and
     the constants of the protocols (a smoke run lists its reduced sizes as a note); every output present;
     partial/<configuration>.json rows equal to the CSV rows; the row sets (and the family column) of every
     CSV; the record fields;
  2  calibration rebuilt from the seeds: theta0 (99 % quantile of |r| at t0), per readout the lifetime full
     scale FS = 2 max |v| over every t, column and inference, q = FS / 2^b, theta_z (99 % quantile of |z| at
     t0) and the mass at |z| = theta_z; in full for every configuration (option --cal main: in full for the
     main configuration and theta0 only for the others); the thresholds of both datapaths per t (rho from the
     law, rho_dig with c_q = (1 + c^2/m)/12) against the records, calibration.csv and fault_free.csv;
  3  re-simulation from the definitions: the fault positions of every instance from the seed sequence; the
     fault-free band counts of every evaluation array (both readouts and datapaths, groups, alarmed
     inferences, codes at a rail; option --base); every class family implemented from the protocol table for
     the first --n-main arrays (default 10) of the main configuration and the first --n-other arrays
     (default 3) of every other one (every array of a smoke run), at every t, both readouts and datapaths,
     against the per-instance records (faulted, fault-free, new, array-level faulted, clipped codes, codes),
     the number of affected groups and the summed |dG| at t0; a count may differ only by the inferences with
     a value within rounding of a threshold or a code within rounding of a rounding tie (reported); the
     incremental arithmetic against the faulted array formed from scratch (first array, t0 and the last t);
  4  from the records: every summary of detection.csv (rates, excess, attributable rate, array rates, the
     bootstrap intervals from regenerated weights, quantiles, share of nearly unchanged devices, groups,
     k*(n), the power and the realized window false-alarm rate at every reported n, the power intervals,
     N90 at both levels, the clipped share), keep.csv, dmin.csv, fault_free.csv, calibration.csv, the audit
     criteria of audit.csv and the summary lines of the run log (where found);
  5  the "expected by construction" statements: on the records (every instance) the identities that are
     exact there (F4 both_low = F7 whole; no change at t0 for abnormal drift and the reference cell; a shared
     readout offset at c = 1 leaves the analog group statistic unchanged), and on the re-simulation the
     formulas (shared offset (1 - c) o q, shared gain 1 + g, reference s_f / s, word-line break before,
     inside and after a group, lost row -x_i D_i, input and word-line bridge dx_i D_i and dx_i (D_i - D_i+1),
     F4 pos_high / pos_low at the targets, a single data device lam |dG|);
  6  R0 type: theta0, the analog thresholds, the ratio scales and the fault-free band counts against the E9
     records (results/E9/20261220_0518, per_time, first n_eval arrays) or the E3.1 counts
     (results/E3.1/20261220_0404) for a full run; not applicable to a smoke run (other sizes).

Readings of the protocol where it leaves a choice (stated so that a mismatch can be traced):
  - fault positions: scalar draws in the protocol's order, integers(0, R), integers(0, C), integers(0, K),
    integers(0, 2) for the polarity, integers(0, 2) for the sign (0 gives +1, 1 gives -1),
    integers(1, 2 (C + K)) for p, then Generator.choice(R m 2, 8, replace=False) for the cells (cell index
    row 2m + column-in-group 2 + polarity); the word-line bridge of a drawn i = R - 1 uses rows R - 2 and R - 1;
  - device targets as E9 (g_min + (1 - g_min) max(+-V, 0)) or E3.1 (g_min + (g_max - g_min) max(+-V, 0));
    the farther level is high (1) for a target below 0.5 and low (0) otherwise;
  - a stuck or soft device replaces or offsets its read conductance (no zero clamp for soft); abnormal drift
    raises the exponent without a new clip and keeps the programmed conductance and the read draw; the
    reference cell as E9 (read at t with the same draw) or E3 (s = (t/t0)^nu_ref); ref_stuck gives s_f = 1;
  - summed |dG| at t0 over the changed devices: the drawn device for F1, F2 and F10, both devices of the pair
    for flip (2 |L_ij|), the k cells for F3; share_null_t0 counts dG strictly below null_tol;
  - affected columns: those with at least one changed device, input or current (the F7 break changes column l
    when 2l + 1 >= p; the bit-line bridge the logical columns of p - 1 and p); affected groups: their groups
    (all K for F11); new alarms per inference: faulted in an affected group and no fault-free alarm there;
  - analog: u' = u + s dr with dr = sum_l w_l dY_l (w = 1 checksum, -lam data) on the base u of E9 (s X D) or
    E3.1 (s times the float32 residual); F8: u' = u + sum_l w_l dv_l with dv = o q (positive offsets, q of that
    readout's ADC), g v or -v; F11: u' = s_f r;
  - digitized: code = clip(numpy round(v / q)) (half to even); the codes of the affected columns are formed
    again from v + s dY; F8 offset code + o then clipped, gain clip(round((1 + g) v / q)), dead 0, a stuck bit on
    the b-bit two's-complement word read back as signed; F11 clip(round(s_f y / q)) for every column;
  - clipped codes (the protocol: faulted codes of the affected columns at either rail, clipped or put there
    by the fault): codes equal to -2^(b-1) or 2^(b-1) - 1; codes = N times the number of affected columns;
    clipped_code_share = sum of clipped / sum of codes over the instances; the fault-free clipped share
    likewise over every column of every array;
  - the array-level fault-free rate f_a of the count rule is the array's alarm rate; k*(n) and N90 over the
    grid values n <= N; the binomial tails from log-gamma sums (not a library routine); a k* within 1e-9 of
    the level and a power within 1e-12 of 0.9 are reported as boundary cases;
  - bootstrap: one generator default_rng(SeedSequence([20261228, 102, m, c])), per replicate
    bincount(integers(0, A, A), minlength=A), replicate = sum w x / sum w; percentile intervals with
    numpy.percentile (linear) at 2.5 and 97.5; quantiles of the faulted rate with numpy.quantile (linear);
  - d_min: the first grid d whose mean power at n = N* is at least 0.9 and the grid d before it, linear in
    Phi^-1(power) (power clipped to [1e-12, 1 - 1e-12]) against ln d; floor: d_min = 0.1; above: nan;
  - keep: t_first and t_keep are nan when no t (or not t0) is detected;
  - fault_free.csv: the digitized threshold in output units theta_z rho_dig q / m; fpr per group and
    inference; calibration.csv: mass_at_theta_z = share of the pooled t0 |z| of the calibration ensemble
    equal to theta_z;
  - audit.csv: max_diff_over_tol, differences in units of their tolerance; a row passes with
    max_diff_over_tol <= 1, codes_differing <= audit_code_share codes_compared and alarm_count_diff = 0;
  - the law uses the plan's law_rows (400,000 in a full run; a smoke run records its own size); should the
    thresholds of a smoke run not follow it, E9's smoke size (20,000 rows) is tried and noted;
  - the run log: the t0 detection lines are required for the main configuration (the log lists no others);
    printed numbers are compared to the rounding of their printed digits;
  - R0 type: the E9 cell of a configuration is records/<configuration>.npz of the E9 run (per_time band,
    ratio and direct); the E3.1 counts are b_s<sigma>_m<m>_c<c>_<readout>.npz (no direct record at c = 2).

Usage (from the repository root):
  python3 -B experiments/E9.1/independent/e91_check.py --run results/E9.1/<runstamp>
  python3 -B experiments/E9.1/independent/e91_check.py --run results/E5.1/<runstamp>
         [--n-main N] [--n-other N] [--cal all|main] [--base all|resim]
The report is printed and written to <run>/independent_check.txt (relative paths, no timings).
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
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import NormalDist  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]

from pcm_drift import checksum, drift_model, encodings, model  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.measured_model import MeasuredLaw  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_1_backtest_scale import build_array  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E9_measured_statistics import build, group_defect, streams, t_grid_of  # noqa: E402
from E9_1_config import CONFIGS as CONFIGS_E91, E91Config, class_list  # noqa: E402
from E5_1_config import CONFIGS_PROV, E51Config  # noqa: E402

# ----------------------------------------------------------------------------------------
# what the protocols fix
# ----------------------------------------------------------------------------------------
KIND_E91, KIND_E51 = "E9.1", "E5.1"
PROTOCOL_E91 = dict(n_eval=500, seed_base=20261228, branch_fault=101, branch_bootstrap=102, n_boot=2000,
                    ci_level=0.95, readouts=["ratio", "direct"], datapaths=["analog", "digital"], adc_bits=8,
                    fs_factor=2.0, level_low=0.0, level_high=1.0, alpha_window=0.01,
                    n_report=[1, 10, 20, 100, 1000], n_star=[20, 100], null_tol=0.05, n_audit=2, audit_tol=1e-9,
                    audit_code_share=1e-3)
GRID_HEAD = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25]          # "1, 2, ..., 20, 25, ..., 2000 (31 values)"
PROTOCOL_E9 = dict(R=128, C=128, n_mvm=2000, n_cal=500, w_sigma=0.5, g_ref=0.5, horizon_s=2.0e8,
                   seed_base=20261220, branch_cal=31, branch_eval=41, law_rows=400_000, law_seed=20261221,
                   fpr0=0.01)
PROTOCOL_CONFIGS = {
    KIND_E91: [["hermes1_m16_c1", "measured", "hermes1", 0.05, 16, 1],
               ["hermes1_m16_c2", "measured", "hermes1", 0.05, 16, 2],
               ["hermes2_m16_c1", "measured", "hermes2", 0.05, 16, 1],
               ["pcmlike_m16_c1", "measured", "pcmlike", 0.05, 16, 1],
               ["hermes1_gmin0_m16_c1", "measured", "hermes1", 0.0, 16, 1]],
    KIND_E51: [["prov_s0.02_m16_c1", "provisional", "b", 0.02, 16, 1],
               ["prov_s0.02_m16_c2", "provisional", "b", 0.02, 16, 2]],
}
MAIN_CONFIG = {KIND_E91: "hermes1_m16_c1", KIND_E51: "prov_s0.02_m16_c1"}
PROTOCOL_SOFT = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0, 4.0, 8.0, 16.0]
PROTOCOL_OFF = [2, 8, 32]
PROTOCOL_GAIN = [0.05, 0.2]
PROTOCOL_E51 = dict(adc_bits=12, sigma_nu=0.02, m=16, n_cal=500, n_eval=500, n_mvm=2000, branch_cal=(15, 16),
                    branch_eval=(25, 26), t_grid=[10.0 ** k for k in range(9)])
N_CLASSES = {8: 117, 12: 141}
FIELDS = ["faulted", "fault_free", "new", "array_faulted", "clipped", "codes"]
OUTPUTS = ["config.json", "detection.csv", "keep.csv", "dmin.csv", "calibration.csv", "fault_free.csv",
           "audit.csv"]
PARTIAL_KEYS = {"detection": "detection.csv", "keep": "keep.csv", "dmin": "dmin.csv", "cal": "calibration.csv",
                "fault_free": "fault_free.csv", "audit": "audit.csv"}
E9_FORMAL = REPO / "results" / "E9" / "20261220_0518"
E31_FORMAL = REPO / "results" / "E3.1" / "20261220_0404"
SMOKE_LAW_ROWS = 20_000
ND = NormalDist()

TOL_REL = 1e-12       # values recomputed exactly (relative)
TOL_RATE = 1e-12      # rates, quantiles and their intervals (absolute; probabilities)
TOL_POW = 1e-10       # binomial powers and window rates (absolute; another tail implementation)
TOL_LAW = 1e-12       # thresholds against the law (relative)
TOL_IDENT = 1e-11     # identities of the fault arithmetic (relative to the largest |value| of the block)
TIE_ANALOG = 1e-9     # a statistic within this relative distance of its threshold counts as a tie
TIE_CODE = 1e-9       # v / q within this distance of a half-integer counts as a rounding tie
P_CLIP = 1e-12        # powers clipped before Phi^-1 in the d_min interpolation


# ----------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------
def reldev(a, b):
    """Elementwise |a - b| / max(|a|, |b|); 0 where equal (also both nan or both inf), inf for one nan."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
    r = np.where(a == b, 0.0, r)
    na, nb = np.isnan(a), np.isnan(b)
    r = np.where(na & nb, 0.0, r)
    r = np.where(na ^ nb, np.inf, r)
    return r


def absdev(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
    d = np.where(a == b, 0.0, d)
    d = np.where(np.isnan(a) & np.isnan(b), 0.0, d)
    return np.where(np.isnan(d), np.inf, d)


class Checker:
    """Collects the largest deviation of every named check."""

    def __init__(self):
        self.items = {}

    def _item(self, name, kind, tol=None):
        if name not in self.items:
            self.items[name] = dict(kind=kind, tol=tol, n=0, bad=0, dev=0.0, where="", info="")
        return self.items[name]

    def _record(self, it, d, mine, ref, where, tol):
        d = np.atleast_1d(d).ravel()
        it["n"] += d.size
        if d.size == 0:
            return
        nb = int(np.count_nonzero(d > tol))
        it["bad"] += nb
        k = int(np.argmax(d))
        if d[k] > it["dev"] or (nb and not it["where"]):
            it["dev"] = float(d[k])
            m_ = np.atleast_1d(mine).ravel()
            r_ = np.atleast_1d(ref).ravel()
            idx = np.unravel_index(k, np.shape(mine)) if np.size(mine) > 1 else ()
            it["where"] = f"{where} {tuple(int(i) for i in idx)}".strip() if idx else where
            it["info"] = f"{m_[k]:.12g} vs {r_[k]:.12g}"

    def rel(self, name, mine, ref, tol, where=""):
        it = self._item(name, "rel", tol)
        if np.shape(mine) != np.shape(ref):
            it["n"] += 1
            it["bad"] += 1
            it["dev"] = np.inf
            it["where"] = f"{where} shape {np.shape(mine)} vs {np.shape(ref)}"
            return
        self._record(it, reldev(mine, ref), mine, ref, where, tol)

    def abs(self, name, mine, ref, tol, where=""):
        it = self._item(name, "abs", tol)
        if np.shape(mine) != np.shape(ref):
            it["n"] += 1
            it["bad"] += 1
            it["dev"] = np.inf
            it["where"] = f"{where} shape {np.shape(mine)} vs {np.shape(ref)}"
            return
        self._record(it, absdev(mine, ref), mine, ref, where, tol)

    def exact(self, name, mine, ref, where=""):
        it = self._item(name, "exact")
        mine = np.asarray(mine)
        ref = np.asarray(ref)
        if mine.shape != ref.shape:
            it["n"] += 1
            it["bad"] += 1
            it["where"] = f"{where} shape {mine.shape} vs {ref.shape}"
            return
        if mine.dtype.kind in "fc" or ref.dtype.kind in "fc":
            neq = ~((mine == ref) | (np.isnan(mine.astype(float)) & np.isnan(ref.astype(float))))
        else:
            neq = mine != ref
        neq = np.atleast_1d(neq).ravel()
        it["n"] += neq.size
        nb = int(np.count_nonzero(neq))
        if nb:
            it["bad"] += nb
            if mine.dtype.kind in "iufb" and ref.dtype.kind in "iufb":
                diff = np.abs(np.atleast_1d(mine).astype(float) - np.atleast_1d(ref).astype(float)).ravel()
                diff = np.where(np.isnan(diff), np.inf, np.where(neq, diff, -1.0))
            else:
                diff = neq.astype(float)
            k = int(np.argmax(diff))
            if diff[k] >= it["dev"]:
                it["dev"] = float(diff[k])
                idx = np.unravel_index(k, mine.shape) if mine.size > 1 else ()
                it["where"] = f"{where} {tuple(int(i) for i in idx)}".strip() if idx else where
                it["info"] = f"{np.atleast_1d(mine).ravel()[k]} vs {np.atleast_1d(ref).ravel()[k]}"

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
            if it["kind"] in ("rel", "abs"):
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
    """The parameters of a plan dict as attributes."""

    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, tuple(v) if isinstance(v, list) else v)


def applicable(cls, ro, dp):
    _, fam, par = cls
    if fam == "readout" and par["kind"] == "bit" and dp == "analog":
        return False
    if fam == "reference" and ro == "direct":
        return False
    return True


# ----------------------------------------------------------------------------------------
# run context and configurations
# ----------------------------------------------------------------------------------------
class Ctx:
    def __init__(self, cj):
        plan = cj["plan"]
        self.plan = plan
        self.smoke = bool(plan.get("smoke", False))
        self.kind = KIND_E51 if ("e51" in plan or any(r[1] == "provisional" for r in plan["configs"])) else KIND_E91
        self.e91 = Plan(plan["e91"])
        self.configs = [tuple(r) for r in plan["configs"]]
        self.classes = [(c[0], c[1], dict(c[2])) for c in plan["classes"]]
        self.names = [c[0] for c in self.classes]
        self.bits = int(self.e91.adc_bits)
        self.lo, self.hi = -2 ** (self.bits - 1), 2 ** (self.bits - 1) - 1
        if self.kind == KIND_E91:
            base = dataclasses.asdict(E9Config())
            base.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in plan["e9"].items()})
            self.e9 = E9Config(**base)
            self.R, self.C, self.N, self.n_cal = self.e9.R, self.e9.C, self.e9.n_mvm, self.e9.n_cal
        else:
            self.cfg, self.e3, self.e31 = E1Config(), E3Config(), E31Config()
            self.p = physics_params(self.cfg)
            self.R, self.C = int(plan["e9"]["R"]), int(plan["e9"]["C"])
            self.N, self.n_cal = int(plan["e9"]["n_mvm"]), int(plan["n_cal"])
        self.n_eval = int(self.e91.n_eval)
        self.law_rows = None


class Conf:
    def __init__(self, ctx, row):
        self.name, self.stats, self.model, self.par, self.m, self.c = row
        self.m, self.c = int(self.m), int(self.c)
        self.K = ctx.C // self.m
        self.lam = self.c / self.m
        self.is_main = self.name == MAIN_CONFIG[ctx.kind]
        if self.stats == "measured":
            self.dev = MODELS[self.model]
            self.g_min = float(self.par)
            self.t_grid = t_grid_of(self.dev, ctx.e9)
        else:
            self.enc = self.model
            self.sig = float(self.par)
            self.g_min = ctx.cfg.g_min
            self.t_grid = list(ctx.e3.t_rel_grid)
        self.T = len(self.t_grid)


# ----------------------------------------------------------------------------------------
# 1  plan and files
# ----------------------------------------------------------------------------------------
def compare_plan(chk, name, got, want, smoke, notes, smoke_ok=()):
    """got, want: dicts; smoke runs may differ in the keys smoke_ok (listed as notes)."""
    diffs = []
    for k in sorted(set(got) | set(want)):
        g, w = got.get(k, "<missing>"), want.get(k, "<missing>")
        if jnorm(g) != jnorm(w):
            if smoke and k in smoke_ok:
                notes.append(f"{name.split(' ')[1]}.{k} {g} (plan {w})")
            else:
                diffs.append(f"{k}: {g} vs {w}")
    chk.flag(name, not diffs, "; ".join(diffs[:6]))


def check_plan(chk, ctx, cj):
    plan = ctx.plan
    notes = []
    want_cls = jnorm(class_list(ctx.bits))
    chk.flag("plan: classes of config.json equal E9_1_config.class_list(adc bits)", jnorm(plan["classes"]) == want_cls,
             f"{len(plan['classes'])} vs {len(want_cls)} classes")
    chk.flag("plan: number of classes as the protocol's table (117 at 8 bits, 141 at 12 bits)",
             len(plan["classes"]) == N_CLASSES.get(ctx.bits, -1), f"{len(plan['classes'])} at {ctx.bits} bits")
    soft = [c[2]["d"] for c in plan["classes"] if c[0].startswith("F1_soft")]
    offs = [c[2]["lsb"] for c in plan["classes"] if c[0].startswith("F8_data_off")]
    gains = [c[2]["g"] for c in plan["classes"] if c[0].startswith("F8_data_gain")]
    chk.flag("plan: soft d grid, offsets and gains equal the protocol",
             soft == PROTOCOL_SOFT and offs == PROTOCOL_OFF and gains == PROTOCOL_GAIN, f"{soft} {offs} {gains}")
    want91 = jnorm(dataclasses.asdict(E91Config()))
    if ctx.kind == KIND_E51:
        want91["adc_bits"] = E51Config().adc_bits
    compare_plan(chk, "plan: e91 parameters equal E9_1_config (E5.1: 12-bit ADC)", plan["e91"], want91, ctx.smoke,
                 notes, smoke_ok=("n_eval", "n_boot"))
    pe = dict(PROTOCOL_E91)
    if ctx.kind == KIND_E51:
        pe["adc_bits"] = PROTOCOL_E51["adc_bits"]
    got = {k: plan["e91"].get(k) for k in pe}
    compare_plan(chk, "plan: e91 parameters equal the protocol's constants", got, pe, ctx.smoke, [],
                 smoke_ok=("n_eval", "n_boot"))
    grid = list(plan["e91"]["n_grid"])
    chk.flag("plan: n grid of the protocol (31 values, 1 ... 25 ... 2000, increasing)",
             len(grid) == 31 and grid[:len(GRID_HEAD)] == GRID_HEAD and grid[-1] == 2000
             and all(a < b for a, b in zip(grid, grid[1:])), f"{grid}")
    want_cfg = PROTOCOL_CONFIGS[ctx.kind]
    mod_cfg = jnorm(CONFIGS_E91 if ctx.kind == KIND_E91 else CONFIGS_PROV)
    chk.flag("plan: configurations of the config module equal the protocol", mod_cfg == want_cfg, f"{mod_cfg}")
    got_cfg = jnorm(plan["configs"])
    if ctx.smoke:
        ok = all(r in want_cfg for r in got_cfg) and len(got_cfg) > 0
        if got_cfg != want_cfg:
            notes.append("configurations " + ", ".join(r[0] for r in got_cfg))
    else:
        ok = got_cfg == want_cfg
    chk.flag("plan: configurations of config.json equal the protocol (a smoke run: a subset)", ok, f"{got_cfg}")
    if ctx.kind == KIND_E91:
        want9 = jnorm(dataclasses.asdict(E9Config()))
        compare_plan(chk, "plan: e9 parameters equal E9_config", plan["e9"], want9, ctx.smoke, notes,
                     smoke_ok=("n_mvm", "n_cal", "law_rows"))
        got = {k: plan["e9"].get(k) for k in PROTOCOL_E9}
        compare_plan(chk, "plan: e9 parameters equal the protocol's constants (E9)", got, PROTOCOL_E9, ctx.smoke, [],
                     smoke_ok=("n_mvm", "n_cal", "law_rows"))
    else:
        cfg, e31 = E1Config(), E31Config()
        got = {"R": plan["e9"].get("R"), "C": plan["e9"].get("C"), "n_mvm": plan["e9"].get("n_mvm"),
               "n_cal": plan.get("n_cal")}
        want = {"R": cfg.R, "C": cfg.C, "n_mvm": e31.n_mvm, "n_cal": e31.n_cal}
        compare_plan(chk, "plan: sizes equal E1_config / E3_1_config", got, want, ctx.smoke, notes,
                     smoke_ok=("n_mvm", "n_cal"))
        want_p = {"R": 128, "C": 128, "n_mvm": PROTOCOL_E51["n_mvm"], "n_cal": PROTOCOL_E51["n_cal"]}
        compare_plan(chk, "plan: sizes equal the protocol's constants (E3.1)", got, want_p, ctx.smoke, [],
                     smoke_ok=("n_mvm", "n_cal"))
        we51 = jnorm(dataclasses.asdict(E51Config()))
        compare_plan(chk, "plan: e51 parameters equal E5_1_config", plan.get("e51", {}), we51, ctx.smoke, notes,
                     smoke_ok=("n_eval", "n_boot", "n_trials"))
        e3 = E3Config()
        chk.flag("plan: E3 time grid and E3.1 branches as the protocol",
                 [float(t) for t in e3.t_rel_grid] == PROTOCOL_E51["t_grid"]
                 and (e31.branch_cal_device, e31.branch_cal_inputs) == PROTOCOL_E51["branch_cal"]
                 and (e31.branch_eval_device, e31.branch_eval_inputs) == PROTOCOL_E51["branch_eval"],
                 "E3 grid or E3.1 branches")
    chk.flag("plan: smoke flag of config.json equals its cli arguments",
             bool(cj.get("cli_args", {}).get("smoke", ctx.smoke)) == ctx.smoke, "smoke flag")
    if ctx.smoke:
        chk.note("(note) smoke run, reduced sizes", "; ".join(notes) if notes else "none listed")


class Tabs:
    def __init__(self, run):
        self.run = run
        self.missing = []
        self.rows = {}
        for f in OUTPUTS:
            p = run / f
            if not p.exists():
                self.missing.append(f)
            elif f.endswith(".csv"):
                self.rows[f] = read_csv(p)
                with open(p, newline="", encoding="utf-8") as fh:
                    self.rows[f + ":header"] = next(csv.reader(fh), [])


def check_files(chk, run, tabs, ctx):
    miss = list(tabs.missing)
    for row in ctx.configs:
        for sub, ext in (("records", "npz"), ("partial", "json")):
            p = run / sub / f"{row[0]}.{ext}"
            if not p.exists():
                miss.append(f"{sub}/{row[0]}.{ext}")
    chk.flag("files: every output of the protocol present (CSVs, records and partial per configuration)",
             not miss, ", ".join(miss))
    if ctx.kind == KIND_E51:
        chk.note("(note) E5.1 part A", "table.csv " + ("present" if (run / "table.csv").exists() else "absent")
                 + "; part A is checked by experiments/E5.1/independent/e51_check.py, not here")


def same_value(csv_val, js_val):
    if js_val is None:
        js_val = ""
    if isinstance(js_val, bool):
        js_val = int(js_val)
    if isinstance(js_val, (int, float)) and csv_val != "":
        try:
            a, b = float(csv_val), float(js_val)
        except ValueError:
            return False
        return a == b or (math.isnan(a) and math.isnan(b))
    return csv_val == str(js_val)


def check_partials(chk, run, tabs, ctx):
    parts = {}
    for row in ctx.configs:
        p = run / "partial" / f"{row[0]}.json"
        if p.exists():
            parts[row[0]] = json.loads(p.read_text(encoding="utf-8"))
    for key, f in PARTIAL_KEYS.items():
        if f not in tabs.rows:
            continue
        rows = []
        for row in ctx.configs:
            rows += parts.get(row[0], {}).get(key, [])
        csv_rows = tabs.rows[f]
        header = tabs.rows[f + ":header"]
        ok = len(rows) == len(csv_rows)
        where = f"{f}: {len(rows)} partial rows vs {len(csv_rows)}"
        if ok:
            for i, (a, b) in enumerate(zip(csv_rows, rows)):
                extra = [k for k in b if k not in header]
                bad = [k for k in header if not same_value(a[k], b.get(k))]
                if bad or extra:
                    ok = False
                    where = f"{f} row {i}: {(bad + extra)[:3]}"
                    break
        chk.flag("partial/<configuration>.json rows equal the CSV rows (every CSV, value by value)", ok, where)
    return parts


def check_rowsets(chk, tabs, ctx, confs):
    e91 = ctx.e91
    fam = {c[0]: c[1] for c in ctx.classes}
    exp = {"detection.csv": [], "keep.csv": [], "dmin.csv": [], "fault_free.csv": [], "calibration.csv": [],
           "audit.csv": []}
    for cf in confs:
        for ro in e91.readouts:
            for dp in e91.datapaths:
                for cls in ctx.classes:
                    if not applicable(cls, ro, dp):
                        continue
                    for t in cf.t_grid:
                        exp["detection.csv"].append((cf.name, ro, dp, cls[0], tkey(t)))
                    for lev in ("group", "array"):
                        exp["keep.csv"].append((cf.name, ro, dp, cls[0], lev))
                for dev in ("data", "checksum"):
                    for lev in ("group", "array"):
                        for t in cf.t_grid:
                            for ns in e91.n_star:
                                exp["dmin.csv"].append((cf.name, ro, dp, dev, lev, tkey(t), str(int(ns))))
                for t in cf.t_grid:
                    exp["fault_free.csv"].append((cf.name, ro, dp, tkey(t)))
        exp["calibration.csv"].append((cf.name,))
        for cls in ctx.classes:
            for a in range(min(int(e91.n_audit), ctx.n_eval)):
                for t in (cf.t_grid[0], cf.t_grid[-1]):
                    exp["audit.csv"].append((cf.name, cls[0], str(a), tkey(t)))
    keyf = {"detection.csv": lambda r: (r["configuration"], r["readout"], r["datapath"], r["class"], tkey(r["t_rel"])),
            "keep.csv": lambda r: (r["configuration"], r["readout"], r["datapath"], r["class"], r["level"]),
            "dmin.csv": lambda r: (r["configuration"], r["readout"], r["datapath"], r["device"], r["level"],
                                   tkey(r["t_rel"]), str(int(float(r["n_star"])))),
            "fault_free.csv": lambda r: (r["configuration"], r["readout"], r["datapath"], tkey(r["t_rel"])),
            "calibration.csv": lambda r: (r["configuration"],),
            "audit.csv": lambda r: (r["configuration"], r["class"], str(int(float(r["array"]))), tkey(r["t_rel"]))}
    for f, want in exp.items():
        if f not in tabs.rows:
            continue
        try:
            got = [keyf[f](r) for r in tabs.rows[f]]
        except (KeyError, ValueError) as e:
            chk.flag(f"rows: row set of {f}", False, f"key column missing: {e}")
            continue
        dup = len(got) - len(set(got))
        missing = [k for k in want if k not in set(got)]
        extra = [k for k in set(got) if k not in set(want)]
        chk.flag(f"rows: row set of {f} as the protocol (every combination once)",
                 not dup and not missing and not extra,
                 f"{len(got)} rows vs {len(want)}; {dup} duplicates; missing {missing[:2]}; extra {extra[:2]}")
    for f in ("detection.csv", "keep.csv"):
        if f in tabs.rows:
            bad = [r["class"] for r in tabs.rows[f] if fam.get(r["class"]) != r.get("family")]
            chk.flag("rows: family column equals the class's family", not bad, f"{f}: {bad[:3]}")


# ----------------------------------------------------------------------------------------
# 2  laws, thresholds and calibration
# ----------------------------------------------------------------------------------------
def law_sigma(ctx, cf, law_rows):
    """sigma(t) of the band per readout: E9's law with read noise, or model.r_moments (provisional)."""
    out = {}
    if cf.stats == "measured":
        e9 = ctx.e9
        law = MeasuredLaw(cf.dev, cf.g_min, e9.w_sigma, e9.R, e9.g_ref, law_rows, e9.law_seed, read_noise=True)
    for ro in ("ratio", "direct"):
        if cf.stats == "measured":
            out[ro] = np.asarray(law.sigma_r(cf.m, cf.c, cf.t_grid, ro == "ratio"))
        else:
            out[ro] = np.array([model.r_moments(cf.enc, cf.m, float(np.log(t)), cf.sig, ctx.p, ro == "ratio",
                                                lam_scale=cf.c)[1] for t in cf.t_grid])
    return out


def thresholds(cf, sig, theta0, q, theta_z):
    cq = (1.0 + cf.c ** 2 / cf.m) / 12.0
    thr = {}
    for ro in ("ratio", "direct"):
        rho = sig[ro] / sig[ro][0]
        thr[(ro, "analog")] = theta0 * rho
        rho_d = np.sqrt(sig[ro] ** 2 + cq * q[ro] ** 2) / np.sqrt(sig[ro][0] ** 2 + cq * q[ro] ** 2)
        thr[(ro, "digital")] = theta_z[ro] * rho_d
    return thr


class State:
    """One array at one time point: inputs, read conductances, outputs, residual, ratio scale."""
    pass


def array_states(ctx, cf, a, branch="eval", t_count=None):
    """Yields the states of array a (calibration or evaluation ensemble) at every t in order."""
    R, C, K, m, c, N = ctx.R, ctx.C, cf.K, cf.m, cf.c, ctx.N
    tg = cf.t_grid if t_count is None else cf.t_grid[:t_count]
    if cf.stats == "measured":
        e9, dev = ctx.e9, cf.dev
        br = e9.branch_eval if branch == "eval" else e9.branch_cal
        rd, rr, ri, rin = streams(e9, br, m, c, a)
        arr = build(e9, dev, cf.g_min, m, c, rd, rin, N)
        W = np.clip(streams(e9, br, m, c, a)[0].normal(0.0, e9.w_sigma, (R, C)), -1.0, 1.0)
        U = np.clip((c / m) * W.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
        V = np.concatenate([W, U], axis=1)
        tgt = (cf.g_min + (1.0 - cf.g_min) * np.maximum(V, 0.0), cf.g_min + (1.0 - cf.g_min) * np.maximum(-V, 0.0))
        X = arr["X"]
        gp_, nu_ = (arr["gp"], arr["gn"]), (arr["nup"], arr["nun"])
        gr, nur = np.array(arr["gr"]), np.array(arr["nur"])
        g0 = None
        for ti, t in enumerate(tg):
            Gp = dev.drifted(arr["gp"], arr["nup"], t)
            Gn = dev.drifted(arr["gn"], arr["nun"], t)
            ep, en = rr.standard_normal((2,) + Gp.shape)
            Rp = dev.read(arr["gp"], Gp, t, ep)
            Rn = dev.read(arr["gn"], Gn, t, en)
            er = rr.standard_normal()
            Gr = float(dev.read(gr, dev.drifted(gr, nur, t), t, er))
            if ti == 0:
                g0 = Gr
            st = State()
            st.ti, st.t, st.X, st.Rp, st.Rn = ti, t, X, Rp, Rn
            st.L = Rp - Rn
            st.s = g0 / Gr
            st.Y = X @ st.L
            st.r = X @ group_defect(st.L, m, c, C)
            st.tgt = tgt
            st.V = V
            eta = (ep, en)

            def drift_dev(i, l, pol, dnu, t=t, eta=eta):
                gpv = np.array(gp_[pol][i, l])
                Gd = dev.drifted(gpv, np.array(nu_[pol][i, l] + dnu), t)
                return float(dev.read(gpv, Gd, t, np.array(eta[pol][i, l])))

            def drift_row(i, pol, dnu, t=t, eta=eta):
                Gd = dev.drifted(gp_[pol][i], nu_[pol][i] + dnu, t)
                return dev.read(gp_[pol][i], Gd, t, eta[pol][i])

            def sref(par, t=t, er=er, g0=g0):
                if par["kind"] == "stuck":
                    return 1.0
                Gd = dev.drifted(gr, np.array(nur + par["dnu"]), t)
                return g0 / float(dev.read(gr, Gd, t, er))

            st.drift_dev, st.drift_row, st.sref = drift_dev, drift_row, sref
            yield st
    else:
        cfg, e3, e31 = ctx.cfg, ctx.e3, ctx.e31
        brs = ((e31.branch_eval_device, e31.branch_eval_inputs) if branch == "eval"
               else (e31.branch_cal_device, e31.branch_cal_inputs))
        state, layout, X = build_array(cf.enc, cf.sig, m, c, a, brs[0], brs[1], cfg, e3, N)
        W = state.W
        U = np.clip(c * (W.reshape(R, K, m).sum(axis=2) / m), -1.0, 1.0)
        V = np.concatenate([W, U], axis=1)
        s_d = cfg.g_max - cfg.g_min
        tgt = (cfg.g_min + s_d * np.maximum(V, 0.0), cfg.g_min + s_d * np.maximum(-V, 0.0))
        pc, nc = layout.pos_cols, layout.neg_cols
        g0_, nu_ = (state.g0[:, pc], state.g0[:, nc]), (state.nu[:, pc], state.nu[:, nc])
        nur = float(state.ref_ratio.nu)
        for ti, t in enumerate(tg):
            g_t = drift_model.conductance_at(state.g0, state.nu, float(t))
            st = State()
            st.ti, st.t, st.X = ti, t, X
            st.Rp, st.Rn = g_t[:, pc], g_t[:, nc]
            st.L = st.Rp - st.Rn
            st.Y = X @ st.L
            st.r = checksum.residuals(st.Y, layout).astype(np.float32).astype(np.float64)
            st.s = encodings._ratio_scale(state, float(t), True)
            st.tgt = tgt
            st.V = V

            def drift_dev(i, l, pol, dnu, t=t):
                return float(drift_model.conductance_at(g0_[pol][i, l], nu_[pol][i, l] + dnu, float(t)))

            def drift_row(i, pol, dnu, t=t):
                return drift_model.conductance_at(g0_[pol][i], nu_[pol][i] + dnu, float(t))

            def sref(par, t=t):
                if par["kind"] == "stuck":
                    return 1.0
                return 1.0 / float(drift_model.drift_factor(nur + par["dnu"], float(t)))

            st.drift_dev, st.drift_row, st.sref = drift_dev, drift_row, sref
            yield st


def codes_of(v, q, ctx):
    return np.clip(np.round(v / q), ctx.lo, ctx.hi)


def zstat(code, cf, C):
    n = code.shape[0]
    return cf.m * code[:, C:] - cf.c * code[:, :C].reshape(n, cf.K, cf.m).sum(axis=2)


def calibrate(ctx, cf, full, say):
    """theta0 from t0; with full, per readout FS over every t, q and theta_z (and the mass at theta_z). Two passes
    over the calibration ensemble: every t for the full scale, then t0 again for the codes."""
    C = ctx.C
    vmax = {"ratio": 0.0, "direct": 0.0}
    a0 = []
    for a in range(ctx.n_cal):
        for st in array_states(ctx, cf, a, branch="cal", t_count=None if full else 1):
            if st.ti == 0:
                a0.append(np.abs(st.s * st.r).ravel() if cf.stats == "provisional" else np.abs(st.r).ravel())
            if full:
                vmax["direct"] = max(vmax["direct"], float(np.abs(st.Y).max()))
                vmax["ratio"] = max(vmax["ratio"], float(np.abs(st.s * st.Y).max()))
    out = {"theta0": float(np.quantile(np.concatenate(a0), 1.0 - ctx_fpr0(ctx)))}
    del a0
    if full:
        qs = {ro: float(ctx.e91.fs_factor) * vmax[ro] / 2 ** ctx.bits for ro in ("ratio", "direct")}
        zz = {"ratio": [], "direct": []}
        for a in range(ctx.n_cal):
            for st in array_states(ctx, cf, a, branch="cal", t_count=1):
                for ro in ("ratio", "direct"):
                    sc = st.s if ro == "ratio" else 1.0          # s(t0) = 1
                    zz[ro].append(np.abs(zstat(codes_of(sc * st.Y, qs[ro], ctx), cf, C)).ravel())
        for ro in ("ratio", "direct"):
            z_ = np.concatenate(zz[ro])
            tz = float(np.quantile(z_, 1.0 - ctx_fpr0(ctx)))
            out[ro] = dict(FS=float(ctx.e91.fs_factor) * vmax[ro], q=qs[ro], theta_z=tz,
                           above=float(np.mean(z_ > tz)), at=float(np.mean(z_ == tz)))
    return out


def ctx_fpr0(ctx):
    return ctx.e9.fpr0 if ctx.kind == KIND_E91 else ctx.e3.fpr0


# ----------------------------------------------------------------------------------------
# 3  fault classes from the protocol table
# ----------------------------------------------------------------------------------------
POL_SIGN = np.array([1.0, -1.0])


def positions(ctx, cf, a):
    rng = np.random.default_rng(np.random.SeedSequence([int(ctx.e91.seed_base), int(ctx.e91.branch_fault), cf.m,
                                                        cf.c, a]))
    R, C, K, m = ctx.R, ctx.C, cf.K, cf.m
    i = int(rng.integers(0, R))
    j = int(rng.integers(0, C))
    k = int(rng.integers(0, K))
    pol = int(rng.integers(0, 2))
    sgn = 1.0 if int(rng.integers(0, 2)) == 0 else -1.0
    p = int(rng.integers(1, 2 * (C + K)))
    cells = rng.choice(R * m * 2, 8, replace=False)
    return dict(i=i, j=j, k=k, pol=pol, sgn=sgn, p=p, cells=np.asarray(cells, dtype=np.int64))


def group_of(cf, C, cols):
    cols = np.asarray(cols)
    return np.where(cols < C, cols // cf.m, cols - C)


def weight_of(cf, C, cols):
    cols = np.asarray(cols)
    return np.where(cols < C, -cf.lam, 1.0)


def effect(ctx, cf, cls, st, pos):
    """The change a class makes at one state: ('dY', cols, dY, dg), ('readout', cols, par, dg) or ('ref', None,
    par, dg); dg is the summed |dG| of the changed devices (nan where the protocol does not define it)."""
    name, fam, par = cls
    R, C, K, m = ctx.R, ctx.C, cf.K, cf.m
    i, j, k, pol, sg, p = pos["i"], pos["j"], pos["k"], pos["pol"], pos["sgn"], pos["p"]
    X = st.X
    G = (st.Rp, st.Rn)
    allc = np.arange(C + K)
    if fam in ("device", "drift") and par["loc"] in ("data", "checksum"):
        l = j if par["loc"] == "data" else C + k
        cols = np.array([l])
        if fam == "drift":
            dG = st.drift_dev(i, l, pol, par["dnu"]) - G[pol][i, l]
            return ("dY", cols, (X[:, i] * (POL_SIGN[pol] * dG))[:, None], abs(dG))
        kind = par["kind"]
        if kind == "flip":
            dL = -2.0 * st.L[i, l]
            return ("dY", cols, (X[:, i] * dL)[:, None], abs(dL))
        if kind == "soft":
            dG = sg * par["d"]
        else:
            tg = st.tgt[pol][i, l]
            lev = {"low": float(ctx.e91.level_low), "high": float(ctx.e91.level_high),
                   "far": float(ctx.e91.level_high) if tg < 0.5 else float(ctx.e91.level_low)}[kind]
            dG = lev - G[pol][i, l]
        return ("dY", cols, (X[:, i] * (POL_SIGN[pol] * dG))[:, None], abs(dG))
    if fam == "multi":
        cells = pos["cells"][:par["k"]]
        rows, cig, pls = cells // (2 * m), (cells // 2) % m, cells % 2
        lcol = k * m + cig
        cols = np.unique(lcol)
        dY = np.zeros((X.shape[0], len(cols)))
        dgs = 0.0
        for r_, l_, p_ in zip(rows, lcol, pls):
            tg = st.tgt[p_][r_, l_]
            lev = float(ctx.e91.level_high) if tg < 0.5 else float(ctx.e91.level_low)
            dG = lev - G[p_][r_, l_]
            dgs += abs(dG)
            dY[:, int(np.searchsorted(cols, l_))] += X[:, r_] * (POL_SIGN[p_] * dG)
        return ("dY", cols, dY, dgs)
    if fam == "row":
        if par["kind"] == "both_low":
            d = -st.L[i]
        elif par["kind"] == "pos_high":
            d = float(ctx.e91.level_high) - st.Rp[i]
        else:
            d = float(ctx.e91.level_low) - st.Rp[i]
        return ("dY", allc, np.outer(X[:, i], d), math.nan)
    if fam == "bitline":
        l = j if par["loc"] == "data" else C + k
        rows = np.arange(R // 2, R) if par["half"] else np.arange(R)
        d = -POL_SIGN[pol] * (X[:, rows] @ G[pol][rows, l])
        return ("dY", np.array([l]), d[:, None], math.nan)
    if fam == "wordline":
        if par["whole"]:
            return ("dY", allc, np.outer(X[:, i], -st.L[i]), math.nan)
        lp, ln = 2 * allc >= p, 2 * allc + 1 >= p
        d = -(lp * st.Rp[i] - ln * st.Rn[i])
        cols = allc[lp | ln]
        return ("dY", cols, np.outer(X[:, i], d[cols]), math.nan)
    if fam == "input":
        dx = (1.0 - X[:, i]) if par["kind"] == "stuck1" else par["g"] * X[:, i]
        return ("dY", allc, np.outer(dx, st.L[i]), math.nan)
    if fam == "drift":                                   # every device of row i
        d = (st.drift_row(i, 0, par["dnu"]) - st.Rp[i]) - (st.drift_row(i, 1, par["dnu"]) - st.Rn[i])
        return ("dY", allc, np.outer(X[:, i], d), math.nan)
    if fam == "bridge":
        if par["kind"] == "bitline":
            pcs = (p - 1, p)
            cur = [X @ G[pc % 2][:, pc // 2] for pc in pcs]
            mean = 0.5 * (cur[0] + cur[1])
            cols = np.unique([pc // 2 for pc in pcs])
            dY = np.zeros((X.shape[0], len(cols)))
            for pc, cu in zip(pcs, cur):
                dY[:, int(np.searchsorted(cols, pc // 2))] += POL_SIGN[pc % 2] * (mean - cu)
            return ("dY", cols, dY, math.nan)
        ii = min(i, R - 2)
        dx = 0.5 * (X[:, ii + 1] - X[:, ii])
        return ("dY", allc, np.outer(dx, st.L[ii] - st.L[ii + 1]), math.nan)
    if fam == "readout":
        if par["loc"] == "data":
            cols = np.array([j])
        elif par["loc"] == "checksum":
            cols = np.array([C + k])
        else:
            cols = np.concatenate([np.arange(k * m, (k + 1) * m), [C + k]])
        return ("readout", cols, par, math.nan)
    if fam == "reference":
        return ("ref", None, par, math.nan)
    raise ValueError(f"unknown class {name}")


def bit_stuck(code, bit, val, bits):
    u = np.mod(code.astype(np.int64), 2 ** bits)
    u = (u | (1 << bit)) if val else (u & ~(1 << bit))
    return np.where(u >= 2 ** (bits - 1), u - 2 ** bits, u)


def bit_stuck_strings(code, bit, val, bits):
    """The same through bit strings (an independent formulation, used in the self-check)."""
    out = np.empty(code.shape, dtype=np.int64)
    flat = code.ravel().astype(np.int64)
    res = {}
    for v in np.unique(flat):
        s = list(format(int(v) & (2 ** bits - 1), f"0{bits}b"))
        s[bits - 1 - bit] = "1" if val else "0"
        u = int("".join(s), 2)
        res[int(v)] = u - 2 ** bits if s[0] == "1" else u
    out.ravel()[:] = [res[int(v)] for v in flat]
    return out


class Base:
    """Fault-free statistics of one state per readout and datapath."""

    def __init__(self, ctx, cf, st, thr, q):
        self.u, self.ex, self.tie, self.cb, self.z, self.v = {}, {}, {}, {}, {}, {}
        C = ctx.C
        for ro in ("ratio", "direct"):
            sc = st.s if ro == "ratio" else 1.0
            th = thr[(ro, "analog")][st.ti]
            u = sc * st.r
            self.u[ro] = u
            self.ex[(ro, "analog")] = np.abs(u) > th
            self.tie[(ro, "analog")] = (np.abs(np.abs(u) - th) <= TIE_ANALOG * th).any(axis=1)
            v = sc * st.Y
            w = v / q[ro]
            self.v[ro] = v
            cb = np.clip(np.round(w), ctx.lo, ctx.hi)
            self.cb[ro] = cb
            z = zstat(cb, cf, C)
            self.z[ro] = z
            self.ex[(ro, "digital")] = np.abs(z) > thr[(ro, "digital")][st.ti]
            self.tie[(ro, "digital")] = (np.abs(w - np.floor(w) - 0.5) < TIE_CODE).any(axis=1)

    def counts(self, ctx, ro, dp):
        ex = self.ex[(ro, dp)]
        rails = 0
        if dp == "digital":
            cb = self.cb[ro]
            rails = int(((cb == ctx.lo) | (cb == ctx.hi)).sum())
        return ex.sum(axis=0), int(ex.any(axis=1).sum()), rails


def faulted(ctx, cf, eff, st, base, ro, dp, thr, q):
    """Per-instance counts [faulted, fault_free, new, array_faulted, clipped, codes], the affected groups, the
    inferences with a tie, and the faulted statistic of the affected groups."""
    C, K = ctx.C, cf.K
    kind, cols, obj, _ = eff
    sc = st.s if ro == "ratio" else 1.0
    th = thr[(ro, dp)][st.ti]
    N = st.X.shape[0]
    groups = np.arange(K) if kind == "ref" else np.unique(group_of(cf, C, cols))
    tie = base.tie[(ro, dp)].copy()
    clipped = ncodes = 0
    if dp == "analog":
        ub = base.u[ro][:, groups]
        if kind == "dY":
            oh = (group_of(cf, C, cols)[:, None] == groups[None, :]).astype(float)
            uf = ub + sc * ((obj * weight_of(cf, C, cols)[None, :]) @ oh)
        elif kind == "readout":
            v = base.v[ro][:, cols]
            if obj["kind"] == "offset":
                dv = np.full_like(v, obj["lsb"] * q[ro])
            elif obj["kind"] == "gain":
                dv = obj["g"] * v
            elif obj["kind"] == "dead":
                dv = -v
            else:
                raise ValueError("bit faults have no analog form")
            oh = (group_of(cf, C, cols)[:, None] == groups[None, :]).astype(float)
            uf = ub + (dv * weight_of(cf, C, cols)[None, :]) @ oh
        else:
            uf = st.sref(obj) * st.r
        stat = np.abs(uf)
        tie |= (np.abs(stat - th) <= TIE_ANALOG * th).any(axis=1)
    else:
        cb = base.cb[ro]
        cfc = cb.copy()
        if kind == "dY":
            w = (base.v[ro][:, cols] + sc * obj) / q[ro]
            cfc[:, cols] = np.clip(np.round(w), ctx.lo, ctx.hi)
            tie |= (np.abs(w - np.floor(w) - 0.5) < TIE_CODE).any(axis=1)
        elif kind == "readout":
            if obj["kind"] == "bit":
                cfc[:, cols] = bit_stuck(cb[:, cols], obj["bit"], obj["value"], ctx.bits)
            elif obj["kind"] == "offset":
                cfc[:, cols] = np.clip(cb[:, cols] + obj["lsb"], ctx.lo, ctx.hi)
            elif obj["kind"] == "gain":
                w = (1.0 + obj["g"]) * base.v[ro][:, cols] / q[ro]
                cfc[:, cols] = np.clip(np.round(w), ctx.lo, ctx.hi)
                tie |= (np.abs(w - np.floor(w) - 0.5) < TIE_CODE).any(axis=1)
            else:
                cfc[:, cols] = 0.0
        else:
            w = st.sref(obj) * st.Y / q[ro]
            cfc = np.clip(np.round(w), ctx.lo, ctx.hi)
            tie |= (np.abs(w - np.floor(w) - 0.5) < TIE_CODE).any(axis=1)
            cols = np.arange(C + K)
        sel = cfc[:, cols]
        clipped = int(((sel == ctx.lo) | (sel == ctx.hi)).sum())
        ncodes = int(sel.size)
        uf = zstat(cfc, cf, C)[:, groups]
        stat = np.abs(uf)
    ex = base.ex[(ro, dp)]
    fb = ex[:, groups].any(axis=1)
    ff = (stat > th).any(axis=1)
    others = np.setdiff1d(np.arange(K), groups)
    arr_f = ff | ex[:, others].any(axis=1)
    cnt = np.array([ff.sum(), fb.sum(), (ff & ~fb).sum(), arr_f.sum(), clipped, ncodes], dtype=np.int64)
    return cnt, groups, int(tie.sum()), uf


# ----------------------------------------------------------------------------------------
# from-scratch formulation of the faulted array (self-check of the incremental arithmetic)
# ----------------------------------------------------------------------------------------
def scratch_outputs(ctx, cf, cls, st, pos):
    """Faulted logical outputs Y' formed from the faulted conductances and inputs (classes with a dY)."""
    name, fam, par = cls
    R, C, K, m = ctx.R, ctx.C, cf.K, cf.m
    i, j, k, pol, sg, p = pos["i"], pos["j"], pos["k"], pos["pol"], pos["sgn"], pos["p"]
    X = st.X.copy()
    Gp, Gn = st.Rp.copy(), st.Rn.copy()
    G = [Gp, Gn]
    if fam in ("device", "drift") and par["loc"] in ("data", "checksum"):
        l = j if par["loc"] == "data" else C + k
        if fam == "drift":
            G[pol][i, l] = st.drift_dev(i, l, pol, par["dnu"])
        elif par["kind"] == "flip":
            G[0][i, l], G[1][i, l] = st.Rn[i, l], st.Rp[i, l]
        elif par["kind"] == "soft":
            G[pol][i, l] = G[pol][i, l] + sg * par["d"]
        else:
            tg = st.tgt[pol][i, l]
            G[pol][i, l] = {"low": 0.0, "high": 1.0, "far": 1.0 if tg < 0.5 else 0.0}[par["kind"]]
    elif fam == "multi":
        for cidx in pos["cells"][:par["k"]]:
            r_, cg, p_ = int(cidx) // (2 * m), (int(cidx) // 2) % m, int(cidx) % 2
            l_ = k * m + cg
            G[p_][r_, l_] = 1.0 if st.tgt[p_][r_, l_] < 0.5 else 0.0
    elif fam == "row":
        if par["kind"] == "both_low":
            Gp[i, :] = 0.0
            Gn[i, :] = 0.0
        else:
            Gp[i, :] = 1.0 if par["kind"] == "pos_high" else 0.0
    elif fam == "bitline":
        l = j if par["loc"] == "data" else C + k
        rows = slice(R // 2, R) if par["half"] else slice(0, R)
        G[pol][rows, l] = 0.0
    elif fam == "wordline":
        phys = np.empty((R, 2 * (C + K)))
        phys[:, 0::2], phys[:, 1::2] = Gp, Gn
        phys[i, (0 if par["whole"] else p):] = 0.0
        Gp, Gn = phys[:, 0::2], phys[:, 1::2]
    elif fam == "input":
        X[:, i] = 1.0 if par["kind"] == "stuck1" else (1.0 + par["g"]) * X[:, i]
    elif fam == "drift":
        Gp[i, :] = st.drift_row(i, 0, par["dnu"])
        Gn[i, :] = st.drift_row(i, 1, par["dnu"])
    elif fam == "bridge" and par["kind"] == "bitline":
        phys = np.empty((R, 2 * (C + K)))
        phys[:, 0::2], phys[:, 1::2] = Gp, Gn
        cur = X @ phys
        cur[:, p - 1] = cur[:, p] = 0.5 * (cur[:, p - 1] + cur[:, p])
        return cur[:, 0::2] - cur[:, 1::2]
    elif fam == "bridge":
        ii = min(i, R - 2)
        xm = 0.5 * (X[:, ii] + X[:, ii + 1])
        X[:, ii] = xm
        X[:, ii + 1] = xm
    else:
        return None
    return X @ (Gp - Gn)


def residual_of(Y, cf, C):
    n = Y.shape[0]
    return Y[:, C:] - cf.lam * Y[:, :C].reshape(n, cf.K, cf.m).sum(axis=2)


# ----------------------------------------------------------------------------------------
# 3  re-simulation of the evaluation arrays
# ----------------------------------------------------------------------------------------
def resimulate(chk, ctx, cf, Z, thr, q, n_cls_arrays, base_all, say, expect):
    """Positions of every instance; base counts of the arrays rebuilt; every class on the first arrays."""
    A, C, K, N = ctx.n_eval, ctx.C, cf.K, ctx.N
    w = cf.name
    # positions of every instance
    P = [positions(ctx, cf, a) for a in range(A)]
    for key in ("i", "j", "k", "pol", "sgn", "p"):
        chk.exact("records: positions (i, j, k, polarity, sign, p) regenerated from the seed sequence, every instance",
                  np.array([x[key] for x in P], dtype=float), Z[f"pos_{key}"].astype(float), f"{w} {key}")
    chk.exact("records: the 8 cells of group k regenerated from the seed sequence, every instance",
              np.stack([x["cells"] for x in P]), Z["cells"].astype(np.int64), w)
    n_base = A if base_all else min(A, n_cls_arrays)
    ties = dict(n=0, inst=0)
    scratch = dict(dev=0.0, codes=0, compared=0)
    for a in range(n_base):
        do_cls = a < n_cls_arrays
        for st in array_states(ctx, cf, a, "eval"):
            ti = st.ti
            chk.rel("re-simulation: ratio scale s(t) of every rebuilt array", st.s, float(Z["s_eval"][a, ti]), TOL_REL,
                    f"{w} array {a} t {st.t:g}")
            base = Base(ctx, cf, st, thr, q)
            for ro in ("ratio", "direct"):
                for dp in ("analog", "digital"):
                    cnt, anyc, rails = base.counts(ctx, ro, dp)
                    chk.exact("re-simulation: fault-free band counts per group and alarmed inferences, both readouts "
                              "and datapaths", np.concatenate([cnt, [anyc]]),
                              np.concatenate([Z[f"cnt_{ro}_{dp}"][a, ti], [Z[f"any_{ro}_{dp}"][a, ti]]]),
                              f"{w} array {a} t {st.t:g} {ro} {dp}")
                    if dp == "digital":
                        chk.exact("re-simulation: fault-free codes at a rail of every column (clip_base)", rails,
                                  int(Z[f"clip_base_{ro}"][a, ti]), f"{w} array {a} t {st.t:g} {ro}")
            if not do_cls:
                continue
            for ci, cls in enumerate(ctx.classes):
                eff = effect(ctx, cf, cls, st, P[a])
                if ti == 0:
                    if cls[1] in ("device", "multi") or (cls[1] == "drift" and cls[2]["loc"] != "row"):
                        chk.rel("re-simulation: summed |dG| at t0 (F1, F2, F3, F10 devices)", eff[3],
                                float(Z["dg_t0"][ci, a]), TOL_REL, f"{w} {cls[0]} array {a}")
                    else:
                        chk.flag("records: summed |dG| at t0 undefined (nan) for the other families",
                                 bool(np.isnan(Z["dg_t0"][ci, a])), f"{w} {cls[0]} array {a}")
                for ro in ("ratio", "direct"):
                    for dp in ("analog", "digital"):
                        if not applicable(cls, ro, dp):
                            continue
                        cnt, groups, ntie, uf = faulted(ctx, cf, eff, st, base, ro, dp, thr, q)
                        rec = Z[f"rec_{ro}_{dp}"][ci, a, ti].astype(np.int64)
                        diff = np.abs(cnt - rec)
                        if ntie and np.any(diff):
                            ties["inst"] += 1
                        ties["n"] += ntie
                        allow = np.array([ntie, ntie, ntie, ntie, ntie * (C + K), 0])
                        chk.exact("re-simulation: per-instance counts of every class (faulted, fault-free, new, array, "
                                  "clipped, codes) beyond rounding ties", (diff > allow).astype(int),
                                  np.zeros(6, int), f"{w} {cls[0]} array {a} t {st.t:g} {ro} {dp}: "
                                                    f"{cnt.tolist()} vs {rec.tolist()}")
                        if ti == 0 and ro == "ratio" and dp == "analog":
                            chk.exact("re-simulation: number of affected groups", len(groups), int(Z["ngroups"][ci, a]),
                                      f"{w} {cls[0]} array {a}")
                        expect.on_class(cf, cls, eff, st, base, ro, dp, uf, groups, P[a], q)
                if a == 0 and ti in (0, cf.T - 1):
                    self_check(ctx, cf, cls, eff, st, base, P[a], q, scratch)
        if a < n_cls_arrays or a % 100 == 99 or a == n_base - 1:
            say(f"#   {w}: array {a + 1} of {n_base} rebuilt" + (" (every class)" if do_cls else ""))
    chk.flag("self-check: incremental arithmetic equals the faulted array formed from scratch (first array, t0 and "
             "last t; group statistics within 1e-11 of the largest output, codes beyond rounding ties)",
             scratch["dev"] <= TOL_IDENT and scratch["codes"] == 0,
             f"{w}: largest relative difference {scratch['dev']:.2e}, {scratch['codes']} codes differing")
    return n_base, ties, scratch


def self_check(ctx, cf, cls, eff, st, base, pos, q, acc):
    C, K = ctx.C, cf.K
    kind, cols, obj, _ = eff
    scale = max(1.0, float(np.abs(st.Y).max()))
    if kind == "dY":
        Yf = scratch_outputs(ctx, cf, cls, st, pos)
        dr_scr = residual_of(Yf, cf, C) - residual_of(st.Y, cf, C)
        oh = (group_of(cf, C, cols)[:, None] == np.arange(K)[None, :]).astype(float)
        dr_inc = (obj * weight_of(cf, C, cols)[None, :]) @ oh
        acc["dev"] = max(acc["dev"], float(np.abs(dr_scr - dr_inc).max()) / scale)
        for ro in ("ratio", "direct"):
            sc = st.s if ro == "ratio" else 1.0
            w_s = sc * Yf / q[ro]
            c_s = np.clip(np.round(w_s), ctx.lo, ctx.hi)
            c_i = base.cb[ro].copy()
            c_i[:, cols] = np.clip(np.round((base.v[ro][:, cols] + sc * obj) / q[ro]), ctx.lo, ctx.hi)
            tie = np.abs(w_s - np.floor(w_s) - 0.5) < 1e-6
            acc["codes"] += int(((c_s != c_i) & ~tie).sum())
            acc["compared"] += c_s.size
    elif kind == "readout":
        for ro in ("ratio", "direct"):
            cb = base.cb[ro][:, cols]
            if obj["kind"] == "bit":
                acc["codes"] += int((bit_stuck(cb, obj["bit"], obj["value"], ctx.bits)
                                     != bit_stuck_strings(cb, obj["bit"], obj["value"], ctx.bits)).sum())
                if ctx.bits == 8:
                    i8 = cb.astype(np.int64).astype(np.int8).view(np.uint8)
                    i8 = (i8 | np.uint8(1 << obj["bit"])) if obj["value"] else (i8 & np.uint8(0xFF ^ (1 << obj["bit"])))
                    acc["codes"] += int((i8.view(np.int8).astype(np.int64)
                                         != bit_stuck(cb, obj["bit"], obj["value"], ctx.bits)).sum())
                acc["compared"] += cb.size
    else:
        sf = st.sref(obj)
        r_scr = residual_of(st.Y, cf, C)
        if cf.stats == "provisional":
            r_scr = r_scr.astype(np.float32).astype(np.float64)
        acc["dev"] = max(acc["dev"], float(np.abs(sf * r_scr - sf * st.r).max()) / scale)


# ----------------------------------------------------------------------------------------
# 5  expected by construction (on the re-simulation)
# ----------------------------------------------------------------------------------------
class Expect:
    def __init__(self, chk, ctx):
        self.chk, self.ctx = chk, ctx
        self.J = []
        self.lam_dg = 0.0

    def ident(self, name, a, b, where, extra=0.0):
        """max(|a - b| - extra) / max(1, max |b|) within TOL_IDENT; extra is an allowance per element."""
        scale = max(1.0, float(np.max(np.abs(b))) if np.size(b) else 1.0)
        d = np.abs(np.asarray(a) - np.asarray(b)) - extra
        d = max(float(np.max(d)), 0.0) / scale if np.size(a) else 0.0
        self.chk.abs(name, d, 0.0, TOL_IDENT, where)

    def on_class(self, cf, cls, eff, st, base, ro, dp, uf, groups, pos, q):
        name, fam, par = cls
        ctx, C, K = self.ctx, self.ctx.C, cf.K
        sc = st.s if ro == "ratio" else 1.0
        w = f"{cf.name} {name} t {st.t:g} {ro}"
        i, k, p = pos["i"], pos["k"], pos["p"]
        X = st.X
        D = st.L[:, C:] - cf.lam * st.L[:, :C].reshape(ctx.R, K, cf.m).sum(axis=2)     # row defects
        if dp == "analog":
            ub = base.u[ro][:, groups]
            du = (uf - ub) / sc if eff[0] == "dY" else None
            if fam == "readout" and par["loc"] == "shared" and par["kind"] == "offset":
                self.ident("expected: a shared readout offset changes the residual by (1 - c) o q (0 at c = 1)",
                           uf - ub, np.full_like(ub, (1 - cf.c) * par["lsb"] * q[ro]), w)
            if fam == "readout" and par["loc"] == "shared" and par["kind"] == "gain":
                # provisional statistics: u holds the float32 residual of E3.1, the gain acts on the outputs
                extra = 0.0 if cf.stats == "measured" else par["g"] * np.abs(ub) * 2.0 ** -23
                self.ident("expected: a shared readout gain multiplies the group residual by 1 + g (provisional: up "
                           "to the float32 rounding of the residual)", uf, (1.0 + par["g"]) * ub, w, extra)
            if fam == "reference":
                self.ident("expected: a faulty reference cell multiplies every residual by s_f / s", uf,
                           (st.sref(par) / st.s) * base.u[ro], w)
            if name in ("F4_both_low", "F7_whole"):
                self.ident("expected: both devices low or a lost word line change the group by -x_i D_i", du,
                           -np.outer(X[:, i], D[i]), w)
            if fam == "wordline" and not par["whole"]:
                for gi, g in enumerate(groups):
                    first, last = 2 * g * cf.m, 2 * (C + g) + 1
                    if p <= first:
                        self.ident("expected: a word-line break before the group changes it by -x_i D_i", du[:, gi],
                                   -X[:, i] * D[i, g], w)
                    elif p == last:
                        self.ident("expected: a break between the two checksum devices changes the group by "
                                   "+x_i G-_ck", du[:, gi], X[:, i] * st.Rn[i, C + g], w)
                    else:
                        lost_p = np.arange(g * cf.m, (g + 1) * cf.m)
                        want = np.zeros(X.shape[0])
                        for l_ in list(lost_p) + [C + g]:
                            wl = 1.0 if l_ >= C else -cf.lam
                            want -= wl * X[:, i] * ((2 * l_ >= p) * st.Rp[i, l_] - (2 * l_ + 1 >= p) * st.Rn[i, l_])
                        self.ident("expected: a break inside the group removes the lost devices with their "
                                   "coefficients", du[:, gi], want, w)
                after = [g for g in range(K) if p > 2 * (C + g) + 1]
                self.chk.flag("expected: a word-line break after the group leaves it unchanged (not affected)",
                              not set(after) & set(groups.tolist()), w)
            if fam == "input":
                dx = (1.0 - X[:, i]) if par["kind"] == "stuck1" else par["g"] * X[:, i]
                self.ident("expected: an input fault changes the group by dx_i D_i", du, np.outer(dx, D[i]), w)
            if fam == "bridge" and par["kind"] == "wordline":
                ii = min(i, ctx.R - 2)
                dx = 0.5 * (X[:, ii + 1] - X[:, ii])
                self.ident("expected: a word-line bridge changes the group by dx_i (D_i - D_i+1)", du,
                           np.outer(dx, D[ii] - D[ii + 1]), w)
            if fam == "device" and par["loc"] == "data" and ro == "direct":
                dg = eff[3]                                   # flip: |dL| = 2 |L_ij|
                self.ident("expected: a single data device moves its row by lam |dG| (x_i lam |dG| in the group)",
                           np.abs(du[:, 0]), X[:, i] * cf.lam * dg, w)
                if par["kind"] in ("low", "high", "far"):
                    self.lam_dg = max(self.lam_dg, dg)
        elif fam == "readout" and par["loc"] == "shared" and par["kind"] in ("offset", "gain"):
            cb = base.cb[ro]
            gcols = np.concatenate([np.arange(k * cf.m, (k + 1) * cf.m), [C + k]])
            zb = base.z[ro][:, k]
            if par["kind"] == "offset":
                ok = ~((cb[:, gcols] + par["lsb"] > ctx.hi).any(axis=1))
                self.chk.exact("expected: a shared offset changes z by m (1 - c) o where no code clips (digitized)",
                               uf[ok, 0], zb[ok] + cf.m * (1 - cf.c) * par["lsb"], w)
            else:
                wv = (1.0 + par["g"]) * base.v[ro][:, gcols] / q[ro]
                ok = ~((np.abs(wv) > ctx.hi).any(axis=1) | (np.abs(base.v[ro][:, gcols] / q[ro]) > ctx.hi).any(axis=1))
                bound = (cf.m + cf.c * cf.m) * (1.0 + par["g"] / 2.0)
                d = np.abs(uf[ok, 0] - (1.0 + par["g"]) * zb[ok])
                self.chk.abs("expected: a shared gain scales z by 1 + g up to rounding (digitized, no clipping)",
                             float(d.max()) / bound if d.size else 0.0, 0.0, 1.0, w)

    def on_targets(self, cf, st):
        """F4 pos_high and pos_low row defects at the targets against the protocol's formulas."""
        ctx, C, K, m, R = self.ctx, self.ctx.C, cf.K, cf.m, self.ctx.R
        tp, tn = st.tgt
        V = st.V
        lam, c = cf.lam, cf.c
        s_v = (1.0 - cf.g_min) if cf.stats == "measured" else (ctx.cfg.g_max - ctx.cfg.g_min)
        Wd, U = V[:, :C].reshape(R, K, m), V[:, C:]
        J = lam * np.maximum(-Wd, 0.0).sum(axis=2) - np.maximum(-U, 0.0)
        hi_p = (1.0 - tn)
        lo_p = -tn
        Dh = hi_p[:, C:] - lam * hi_p[:, :C].reshape(R, K, m).sum(axis=2)
        Dl = lo_p[:, C:] - lam * lo_p[:, :C].reshape(R, K, m).sum(axis=2)
        w = f"{cf.name} targets"
        self.ident("expected: F4 pos_high gives the row defect (1 - g_min)((1 - c) + J) at the targets", Dh,
                   s_v * ((1 - c) + J), w)
        self.ident("expected: F4 pos_low gives the row defect (1 - g_min) J - (1 - c) g_min at the targets", Dl,
                   s_v * J - (1 - c) * cf.g_min, w)
        self.J.append(float(J.mean()) / c)


# ----------------------------------------------------------------------------------------
# 4  summaries from the records
# ----------------------------------------------------------------------------------------
class BinomTables:
    """P(Bin(n, x / N) >= k) for every count x = 0 ... N and k = 0 ... n + 1 (built per n)."""

    def __init__(self, N):
        self.N = N
        self.lg = np.array([math.lgamma(i + 1.0) for i in range(N + 1)])
        p = np.arange(N + 1) / N
        with np.errstate(divide="ignore"):
            self.lp = np.log(p)
            self.lq = np.log1p(-p)

    def table(self, n):
        i = np.arange(n + 1)
        lc = self.lg[n] - self.lg[i] - self.lg[n - i]
        with np.errstate(invalid="ignore"):
            a = np.where(i[None, :] == 0, 0.0, i[None, :] * self.lp[:, None])
            b = np.where((n - i)[None, :] == 0, 0.0, (n - i)[None, :] * self.lq[:, None])
        pmf = np.exp(lc[None, :] + a + b)
        out = np.zeros((self.N + 1, n + 2))
        out[:, :n + 1] = np.cumsum(pmf[:, ::-1], axis=1)[:, ::-1]
        return np.minimum(out, 1.0)


def kstar_of(Tn, counts, alpha):
    u, mult = np.unique(counts, return_counts=True)
    mt = (mult.astype(float) @ Tn[u]) / counts.size
    k = int(np.argmax(mt <= alpha))
    near = abs(mt[k] - alpha) <= 1e-9 * alpha or (k > 0 and abs(mt[k - 1] - alpha) <= 1e-9 * alpha)
    return k, mt, bool(near)


def same_threshold(k, given, mt, alpha):
    """Whether two thresholds differ only on a range of k over which the mean tail equals the level to 1e-9
    (a few instances with high rates contribute 1 / A each): the smallest k there depends on the rounding."""
    lo, hi = min(k, given), max(k, given)
    return bool((np.abs(mt[lo:hi] - alpha) <= 1e-9 * alpha).all()) and mt[hi] <= alpha * (1 + 1e-9)


def boot_weights(ctx, cf, A):
    brng = np.random.default_rng(np.random.SeedSequence([int(ctx.e91.seed_base), int(ctx.e91.branch_bootstrap),
                                                         cf.m, cf.c]))
    return np.stack([np.bincount(brng.integers(0, A, A), minlength=A) for _ in range(int(ctx.e91.n_boot))]
                    ).astype(np.float64)


def pct(boot, level):
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return np.percentile(boot, lo, axis=0), np.percentile(boot, hi, axis=0)


def boot_ci(W, x, level):
    """x: (classes, A, T) -> (lo, hi) each (classes, T)."""
    nc, A, T = x.shape
    rep = (W @ x.transpose(1, 0, 2).reshape(A, nc * T)) / W.sum(axis=1)[:, None]
    lo, hi = pct(rep, level)
    return lo.reshape(nc, T), hi.reshape(nc, T)


def summarize(ctx, cf, Z, W, run_k):
    """Every value of detection.csv, keep.csv, dmin.csv and fault_free.csv recomputed from the records.
    run_k: the thresholds k*(n) of detection.csv, taken where they are the same up to rounding (same_threshold)."""
    e91 = ctx.e91
    A, N, T, C, K = ctx.n_eval, ctx.N, cf.T, ctx.C, cf.K
    grid = [int(n) for n in e91.n_grid if int(n) <= N]
    rep = [int(n) for n in e91.n_report if int(n) <= N]
    alpha = float(e91.alpha_window)
    lev = float(e91.ci_level)
    out = {"det": {}, "keep": {}, "dmin": {}, "ff": {}, "near_k": 0, "near_p": 0, "same_k": 0}
    blocks = {}
    for ro in e91.readouts:
        for dp in e91.datapaths:
            ci = [i for i, cl in enumerate(ctx.classes) if applicable(cl, ro, dp)]
            rec = Z[f"rec_{ro}_{dp}"][ci].astype(np.int64)
            anyb = Z[f"any_{ro}_{dp}"].astype(np.int64)
            blocks[(ro, dp)] = dict(ci=ci, rec=rec, anyb=anyb, pm={}, kst={}, wfa={}, pw={})
    tabs = BinomTables(N)
    for n in grid:
        Tn = tabs.table(n)
        for (ro, dp), B in blocks.items():
            rec, anyb = B["rec"], B["anyb"]
            nc = rec.shape[0]
            for level in ("group", "array"):
                fcnt = rec[..., 1] if level == "group" else np.broadcast_to(anyb[None], (nc, A, T))
                pcnt = rec[..., 0] if level == "group" else rec[..., 3]
                kst = np.zeros((nc, T), np.int64)
                wfa = np.zeros((nc, T))
                cache = {}
                for c_ in range(nc):
                    for t_ in range(T):
                        v = np.ascontiguousarray(fcnt[c_, :, t_])
                        key = v.tobytes()
                        if key not in cache:
                            cache[key] = kstar_of(Tn, v, alpha)
                            out["near_k"] += cache[key][2]
                        k_, mt, _ = cache[key]
                        given = run_k.get((ro, dp, ctx.names[B["ci"][c_]], tkey(cf.t_grid[t_]), level, n), k_)
                        if given != k_ and same_threshold(k_, given, mt, alpha):
                            k_, out["same_k"] = given, out["same_k"] + 1
                        kst[c_, t_], wfa[c_, t_] = k_, mt[k_]
                pw = Tn[pcnt, kst[:, None, :]]
                B["pm"][(level, n)] = pw.mean(axis=1)
                if n in rep:
                    B["kst"][(level, n)] = kst
                    B["wfa"][(level, n)] = wfa
                if n in (20, 100):
                    B["pw"][(level, n)] = pw
        del Tn
    soft_idx = {}
    for dev_, fam in (("data", "F1"), ("checksum", "F2")):
        soft_idx[dev_] = [ctx.names.index(f"{fam}_soft{d:g}") for d in PROTOCOL_SOFT]
    for (ro, dp), B in blocks.items():
        rec, anyb, ci = B["rec"], B["anyb"], B["ci"]
        nc = rec.shape[0]
        f, b, nw, fa = (rec[..., x] / N for x in range(4))
        rates = {"detection": f.mean(axis=1), "fault_free": b.mean(axis=1), "excess": (f - b).mean(axis=1),
                 "attributable": nw.mean(axis=1), "array_detection": fa.mean(axis=1)}
        aff = (anyb / N).mean(axis=0)
        ci_ = {"detection": boot_ci(W, f, lev), "excess": boot_ci(W, f - b, lev), "attributable": boot_ci(W, nw, lev)}
        for level in ("group", "array"):
            for n in (20, 100):
                if (level, n) in B["pw"]:
                    ci_[f"power_{level}_{n}"] = boot_ci(W, B["pw"][(level, n)], lev)
        qs = np.quantile(f, [0.1, 0.5, 0.9], axis=1)
        pm = {lv: np.stack([B["pm"][(lv, n)] for n in grid], axis=-1) for lv in ("group", "array")}   # (nc, T, G)
        n90 = {}
        for lv in ("group", "array"):
            reach = pm[lv] >= 0.9
            out["near_p"] += int((np.abs(pm[lv] - 0.9) <= 1e-12).sum())
            idx = np.argmax(reach, axis=-1)
            n90[lv] = np.where(reach.any(axis=-1), np.array(grid, float)[idx], np.inf)
        clip_share = None
        if dp == "digital":
            with np.errstate(invalid="ignore", divide="ignore"):
                clip_share = rec[..., 4].sum(axis=1) / rec[..., 5].sum(axis=1)
        for c_, gci in enumerate(ci):
            cls = ctx.classes[gci]
            for t_ in range(T):
                row = {"n_instances": A, "groups_mean": float(Z["ngroups"][gci].mean())}
                for k_, v_ in rates.items():
                    row[k_] = float(v_[c_, t_])
                row["array_fault_free"] = float(aff[t_])
                for k_, (lo, hi) in ci_.items():
                    row[k_ + "_lo"], row[k_ + "_hi"] = float(lo[c_, t_]), float(hi[c_, t_])
                row["p_q10"], row["p_q50"], row["p_q90"] = (float(qs[x, c_, t_]) for x in range(3))
                if cls[1] in ("device", "multi"):
                    row["share_null_t0"] = float(np.mean(Z["dg_t0"][gci] < float(e91.null_tol)))
                for lv in ("group", "array"):
                    row[f"n90_{lv}"] = float(n90[lv][c_, t_])
                    for n in rep:
                        row[f"power_{lv}_{n}"] = float(B["pm"][(lv, n)][c_, t_])
                        row[f"kstar_{lv}_{n}"] = int(B["kst"][(lv, n)][c_, t_])
                        row[f"window_fpr_{lv}_{n}"] = float(B["wfa"][(lv, n)][c_, t_])
                if clip_share is not None:
                    row["clipped_code_share"] = float(clip_share[c_, t_])
                out["det"][(ro, dp, cls[0], tkey(cf.t_grid[t_]))] = row
            for lv in ("group", "array"):
                kr = {"n90_t0": float(n90[lv][c_, 0])}
                for ns in e91.n_star:
                    det = n90[lv][c_] <= int(ns)
                    kr[f"detected_t0_{ns}"] = int(det[0])
                    kr[f"detected_count_{ns}"] = int(det.sum())
                    kr[f"t_first_{ns}"] = float(cf.t_grid[int(np.argmax(det))]) if det.any() else math.nan
                    if det[0]:
                        run_ = int(np.argmin(det)) if not det.all() else T
                        kr[f"t_keep_{ns}"] = float(cf.t_grid[run_ - 1])
                    else:
                        kr[f"t_keep_{ns}"] = math.nan
                out["keep"][(ro, dp, cls[0], lv)] = kr
        pos_in_block = {g: c_ for c_, g in enumerate(ci)}
        for dev_ in ("data", "checksum"):
            for lv in ("group", "array"):
                for t_ in range(T):
                    for ns in e91.n_star:
                        if int(ns) not in grid:
                            continue
                        pw = [float(B["pm"][(lv, int(ns))][pos_in_block[g], t_]) for g in soft_idx[dev_]]
                        out["dmin"][(ro, dp, dev_, lv, tkey(cf.t_grid[t_]), str(int(ns)))] = dmin_of(pw)
        th = Z[f"thr_{ro}_{dp}"]
        for t_ in range(T):
            ffr = {"threshold": float(th[t_]) * (1.0 if dp == "analog" else float(Z[f"q_{ro}"]) / cf.m),
                   "fpr": float(Z[f"cnt_{ro}_{dp}"][:, t_].astype(np.int64).sum()) / (A * N * K),
                   "array_alarm": float(Z[f"any_{ro}_{dp}"][:, t_].astype(np.int64).sum()) / (A * N)}
            if dp == "digital":
                ffr["clipped_code_share"] = (float(Z[f"clip_base_{ro}"][:, t_].astype(np.int64).sum())
                                             / (A * N * (C + K)))
            out["ff"][(ro, dp, tkey(cf.t_grid[t_]))] = ffr
    return out


def dmin_of(pw):
    out = {f"power_d{d:g}": p for d, p in zip(PROTOCOL_SOFT, pw)}
    i = next((k for k, p in enumerate(pw) if p >= 0.9), None)
    if i is None:
        out["d_min"], out["flag"] = math.nan, "above"
    elif i == 0:
        out["d_min"], out["flag"] = PROTOCOL_SOFT[0], "floor"
    else:
        z = [ND.inv_cdf(min(max(x, P_CLIP), 1.0 - P_CLIP)) for x in (pw[i - 1], pw[i])]
        fr = (ND.inv_cdf(0.9) - z[0]) / (z[1] - z[0])
        l0, l1 = math.log(PROTOCOL_SOFT[i - 1]), math.log(PROTOCOL_SOFT[i])
        out["d_min"], out["flag"] = math.exp(l0 + fr * (l1 - l0)), ""
    return out


COL_GROUPS = [
    ("detection.csv: rates (detection, fault_free, excess, attributable, array rates) from the records",
     lambda c: c in ("detection", "fault_free", "excess", "attributable", "array_detection", "array_fault_free"),
     "abs", TOL_RATE),
    ("detection.csv: bootstrap intervals of detection, excess and attributable (regenerated weights)",
     lambda c: re.fullmatch(r"(detection|excess|attributable)_(lo|hi)", c) is not None, "abs", TOL_RATE),
    ("detection.csv: quantiles p_q10, p_q50, p_q90 of the faulted rate",
     lambda c: c in ("p_q10", "p_q50", "p_q90"), "abs", TOL_RATE),
    ("detection.csv: n_instances, groups_mean, share_null_t0",
     lambda c: c in ("n_instances", "groups_mean", "share_null_t0"), "abs", TOL_RATE),
    ("detection.csv: k*(n) of the count rule at every reported n, both levels",
     lambda c: c.startswith("kstar_"), "exact", None),
    ("detection.csv: power and realized window false-alarm rate at every reported n, both levels",
     lambda c: re.fullmatch(r"(power|window_fpr)_(group|array)_\d+", c) is not None, "abs", TOL_POW),
    ("detection.csv: percentile intervals of the power at n = 20 and 100, both levels",
     lambda c: re.fullmatch(r"power_(group|array)_\d+_(lo|hi)", c) is not None, "abs", TOL_POW),
    ("detection.csv: N90 at both levels (grid n <= N, inf when not reached)",
     lambda c: c.startswith("n90_"), "exact", None),
    ("detection.csv: clipped_code_share of the affected columns",
     lambda c: c == "clipped_code_share", "abs", TOL_RATE),
]


def compare_rows(chk, csv_rows, mine, keyf, groups, label, where_prefix):
    """Compare every column of the CSV rows with the recomputed values; columns not computed fail."""
    seen = set()
    for r in csv_rows:
        key = keyf(r)
        if key not in mine:
            continue
        my = mine[key]
        seen.add(key)
        for col, val in r.items():
            if col in ("configuration", "readout", "datapath", "class", "family", "t_rel", "level", "device",
                       "n_star", "statistics", "m", "c"):
                continue
            grp = next((g for g in groups if g[1](col)), None)
            if grp is None:
                chk.flag(f"{label}: every column recomputed", False, f"{col} not recomputed")
                continue
            if grp[2] == "skip":
                continue
            if col not in my:
                chk.flag(f"{label}: column present exactly where the protocol defines it",
                         val == "", f"{where_prefix} {key} {col}={val}")
                continue
            w = f"{where_prefix} {' '.join(map(str, key))} {col}"
            if grp[2] == "str":
                chk.exact(grp[0], np.array(str(my[col])), np.array(val), w)
                continue
            try:
                ref = fnum(val)
            except ValueError:
                chk.flag(grp[0], False, f"{w}: not a number ({val})")
                continue
            if grp[2] == "exact":
                chk.exact(grp[0], np.float64(my[col]), np.float64(ref), w)
            elif grp[2] == "rel":
                chk.rel(grp[0], my[col], ref, grp[3], w)
            else:
                chk.abs(grp[0], my[col], ref, grp[3], w)
        for col in my:
            if col not in r:
                chk.flag(f"{label}: column present exactly where the protocol defines it", False,
                         f"{where_prefix} {key} {col} missing")
    return seen


KEEP_GROUPS = [("keep.csv: n90_t0, t_first, t_keep, detected_t0, detected_count from N90 of the records",
                lambda c: True, "exact", None)]
DMIN_GROUPS = [("dmin.csv: mean power at n = N* of every soft fault size", lambda c: c.startswith("power_d"), "abs",
                TOL_POW),
               ("dmin.csv: d_min and flag (checked below from the row's powers)", lambda c: c in ("d_min", "flag"),
                "skip", None)]
FF_GROUPS = [("fault_free.csv: thresholds of both datapaths (digitized theta_z rho_dig q / m)",
              lambda c: c == "threshold", "rel", TOL_REL),
             ("fault_free.csv: fault-free rates and clipped share from the records",
              lambda c: c in ("fpr", "array_alarm", "clipped_code_share"), "abs", TOL_RATE)]


def check_summaries(chk, tabs, ctx, cf, S):
    w = cf.name
    det = [r for r in tabs.rows.get("detection.csv", []) if r["configuration"] == cf.name]
    seen = compare_rows(chk, det, S["det"], lambda r: (r["readout"], r["datapath"], r["class"], tkey(r["t_rel"])),
                        COL_GROUPS, "detection.csv", w)
    chk.flag("detection.csv: every recomputed row found in the CSV", len(seen) == len(S["det"]),
             f"{w}: {len(seen)} of {len(S['det'])}")
    kp = [r for r in tabs.rows.get("keep.csv", []) if r["configuration"] == cf.name]
    seen = compare_rows(chk, kp, S["keep"], lambda r: (r["readout"], r["datapath"], r["class"], r["level"]),
                        KEEP_GROUPS, "keep.csv", w)
    chk.flag("keep.csv: every recomputed row found in the CSV", len(seen) == len(S["keep"]), w)
    dm = [r for r in tabs.rows.get("dmin.csv", []) if r["configuration"] == cf.name]
    keyd = lambda r: (r["readout"], r["datapath"], r["device"], r["level"], tkey(r["t_rel"]),  # noqa: E731
                      str(int(float(r["n_star"]))))
    seen = compare_rows(chk, dm, {k: {c: v for c, v in x.items() if c.startswith("power_d")} for k, x in
                                  S["dmin"].items()}, keyd, DMIN_GROUPS, "dmin.csv", w)
    chk.flag("dmin.csv: every recomputed row found in the CSV", len(seen) == len(S["dmin"]), w)
    # d_min and flag from the row's own powers (Phi^-1 is too steep near 1 to compare across two tail
    # implementations; the powers themselves are compared above)
    worst = 0.0
    for r in dm:
        try:
            pw = [fnum(r[f"power_d{d:g}"]) for d in PROTOCOL_SOFT]
        except (KeyError, ValueError):
            chk.flag("dmin.csv: d_min from the row's powers (interpolation in Phi^-1(power) against ln d)", False,
                     f"{w} {keyd(r)}: powers missing")
            continue
        own = dmin_of(pw)
        wr = f"{w} {' '.join(keyd(r))}"
        try:
            chk.rel("dmin.csv: d_min from the row's powers (interpolation in Phi^-1(power) against ln d)",
                    own["d_min"], fnum(r["d_min"]), TOL_REL, wr)
        except ValueError:
            chk.flag("dmin.csv: d_min from the row's powers (interpolation in Phi^-1(power) against ln d)", False,
                     f"{wr}: d_min {r['d_min']}")
        chk.exact("dmin.csv: flag (floor at d = 0.1, above when not reached at d = 16)", np.array(own["flag"]),
                  np.array(r["flag"]), wr)
        mine = S["dmin"].get(keyd(r))
        if mine is not None and np.isfinite(mine["d_min"]) and np.isfinite(own["d_min"]):
            worst = max(worst, abs(mine["d_min"] / own["d_min"] - 1.0))
    chk.note(f"(info) {w}: d_min from the recomputed powers against the run's",
             f"largest relative difference {worst:.1e} (large only where a power lies within about 1e-11 of 1)")
    ff = [r for r in tabs.rows.get("fault_free.csv", []) if r["configuration"] == cf.name]
    seen = compare_rows(chk, ff, S["ff"], lambda r: (r["readout"], r["datapath"], tkey(r["t_rel"])), FF_GROUPS,
                        "fault_free.csv", w)
    chk.flag("fault_free.csv: every recomputed row found in the CSV", len(seen) == len(S["ff"]), w)


def check_records_shape(chk, ctx, cf, Z):
    w = cf.name
    A, T = ctx.n_eval, cf.T
    chk.exact("records: class names and field names as the plan and the protocol",
              np.array(list(Z["class_names"]) + list(Z["fields"])), np.array(ctx.names + FIELDS), w)
    chk.rel("records: t_rel equal the time grid of the protocol", Z["t_rel"], np.array(cf.t_grid), TOL_REL, w)
    bad = []
    for ro in ctx.e91.readouts:
        for dp in ctx.e91.datapaths:
            rec = Z[f"rec_{ro}_{dp}"]
            if rec.shape != (len(ctx.classes), A, T, 6):
                bad.append(f"{ro} {dp} shape {rec.shape}")
                continue
            for ci, cls in enumerate(ctx.classes):
                r = rec[ci]
                if not applicable(cls, ro, dp):
                    if not np.all(r == -1):
                        bad.append(f"{cls[0]} {ro} {dp} not -1")
                    continue
                anyb = Z[f"any_{ro}_{dp}"]
                ok = (np.all(r[..., 2] <= r[..., 0]) and np.all(r[..., 0] <= r[..., 3]) and np.all(r[..., 1] <= anyb)
                      and np.all(r[..., 0] - r[..., 2] <= r[..., 1]) and np.all(r[..., :4] >= 0)
                      and np.all(r[..., :4] <= ctx.N) and np.all(r[..., 4] <= r[..., 5]))
                if dp == "digital":
                    ok &= bool(np.all(r[..., 5] % ctx.N == 0) and np.all(r[..., 5] > 0))
                else:
                    ok &= bool(np.all(r[..., 4:] == 0))
                if not ok:
                    bad.append(f"{cls[0]} {ro} {dp}")
    chk.flag("records: counts consistent (new <= faulted <= array, fault-free <= array count, codes = N x columns; "
             "-1 where not applicable)", not bad, f"{w}: {bad[:3]}")


def check_record_identities(chk, ctx, cf, Z):
    """Expected by construction, exact on the records of every instance."""
    w = cf.name
    nm = ctx.names
    for ro in ctx.e91.readouts:
        for dp in ctx.e91.datapaths:
            rec = Z[f"rec_{ro}_{dp}"]
            anyb = Z[f"any_{ro}_{dp}"]
            chk.exact("expected (records): F4 both_low and F7 whole give the same counts (both -x_i D_i)",
                      rec[nm.index("F4_both_low")], rec[nm.index("F7_whole")], f"{w} {ro} {dp}")
            for cls in ctx.classes:
                if not applicable(cls, ro, dp):
                    continue
                r = rec[nm.index(cls[0])]
                if cls[1] in ("drift", "reference"):
                    chk.exact("expected (records): abnormal drift and a faulty reference cell change nothing at t0",
                              np.stack([r[:, 0, 0], r[:, 0, 2], r[:, 0, 3]]),
                              np.stack([r[:, 0, 1], np.zeros_like(r[:, 0, 2]), anyb[:, 0]]), f"{w} {cls[0]} {ro} {dp}")
                if (cls[1] == "readout" and cls[2]["loc"] == "shared" and cls[2]["kind"] == "offset" and dp == "analog"
                        and cf.c == 1):
                    chk.exact("expected (records): a shared readout offset at c = 1 leaves the analog group "
                              "statistic unchanged", np.stack([r[..., 0], r[..., 2], r[..., 3]]),
                              np.stack([r[..., 1], np.zeros_like(r[..., 2]), anyb]), f"{w} {cls[0]} {ro}")


# ----------------------------------------------------------------------------------------
# calibration.csv and thresholds
# ----------------------------------------------------------------------------------------
def check_calibration(chk, ctx, cf, Z, cal, sig, tabs, full):
    w = cf.name
    chk.rel("calibration: theta0 rebuilt from the calibration ensemble (numpy quantile, linear)", cal["theta0"],
            float(Z["theta0"]), TOL_REL, w)
    rows = [r for r in tabs.rows.get("calibration.csv", []) if r["configuration"] == cf.name]
    if len(rows) != 1:
        chk.flag("calibration.csv: one row per configuration", False, w)
        return
    r = rows[0]
    chk.flag("calibration.csv: statistics, m, c, adc_bits as the plan",
             r["statistics"] == cf.stats and int(float(r["m"])) == cf.m and int(float(r["c"])) == cf.c
             and int(float(r["adc_bits"])) == ctx.bits, w)
    chk.rel("calibration.csv: theta0", fnum(r["theta0"]), cal["theta0"], TOL_REL, w)
    cq = (1.0 + cf.c ** 2 / cf.m) / 12.0
    for ro in ("ratio", "direct"):
        q = float(Z[f"q_{ro}"])
        if full:
            c_ = cal[ro]
            chk.rel("calibration: full scale FS = 2 max |v| over every t of the calibration ensemble, per readout",
                    c_["FS"], float(Z[f"FS_{ro}"]), TOL_REL, f"{w} {ro}")
            chk.rel("calibration: LSB q = FS / 2^b", c_["q"], q, TOL_REL, f"{w} {ro}")
            chk.exact("calibration: theta_z (99 % quantile of |z| at t0, lattice value)", c_["theta_z"],
                      float(Z[f"theta_z_{ro}"]), f"{w} {ro}")
            chk.flag("calibration: theta_z is an integer and P(|z| > theta_z) <= 1 % <= P(|z| >= theta_z)",
                     float(c_["theta_z"]).is_integer() and c_["above"] <= ctx_fpr0(ctx) <= c_["above"] + c_["at"],
                     f"{w} {ro}: theta_z {c_['theta_z']}, above {c_['above']:.5f}, at {c_['at']:.5f}")
        chk.rel("calibration.csv: FS, lsb, theta_z and theta_z q/m per readout",
                np.array([fnum(r[f"FS_{ro}"]), fnum(r[f"lsb_{ro}"]), fnum(r[f"theta_z_{ro}"]),
                          fnum(r[f"theta_code_{ro}"])]),
                np.array([float(Z[f"FS_{ro}"]), q, float(Z[f"theta_z_{ro}"]), float(Z[f"theta_z_{ro}"]) * q / cf.m]),
                TOL_REL, f"{w} {ro}")
        if full:
            chk.abs("calibration.csv: mass_at_theta_z = share of the calibration |z| at t0 equal to theta_z",
                    fnum(r.get(f"mass_at_theta_z_{ro}", "")), cal[ro]["at"], TOL_RATE, f"{w} {ro}")
        else:
            chk.flag("calibration.csv: mass_at_theta_z present (not rebuilt: --cal main)",
                     np.isfinite(fnum(r.get(f"mass_at_theta_z_{ro}", ""))), f"{w} {ro}")
        chk.rel("calibration.csv: sigma_law(t0) and quantization share c_q q^2 / sigma(t0)^2",
                np.array([fnum(r[f"sigma_law_t0_{ro}"]), fnum(r[f"quantization_share_t0_{ro}"])]),
                np.array([sig[ro][0], cq * q * q / sig[ro][0] ** 2]), TOL_REL, f"{w} {ro}")


def resolve_law(chk, ctx, cf, Z, theta0, q, theta_z):
    """The law sigma(t); a smoke run falls back to E9's smoke size if the plan's size does not give the run's
    thresholds."""
    sizes = [None]
    if cf.stats == "measured":
        sizes = [int(ctx.e9.law_rows)]
        if ctx.smoke and int(ctx.e9.law_rows) != SMOKE_LAW_ROWS:
            sizes.append(SMOKE_LAW_ROWS)
    best = None
    for n_rows in sizes:
        sig = law_sigma(ctx, cf, n_rows)
        thr = thresholds(cf, sig, theta0, q, theta_z)
        dev = max(float(np.max(reldev(thr[k], Z[f"thr_{k[0]}_{k[1]}"]))) for k in thr)
        if best is None or dev < best[0]:
            best = (dev, n_rows, sig, thr)
        if dev <= TOL_LAW:
            break
    dev, n_rows, sig, thr = best
    if cf.stats == "measured" and n_rows != int(ctx.e9.law_rows):
        chk.flag("thresholds: the law size recorded in the plan gives the run's thresholds", False,
                 f"{cf.name}: they follow {n_rows} rows (E9's smoke size), the plan records {ctx.e9.law_rows}")
    elif cf.stats == "measured":
        chk.flag("thresholds: the law size recorded in the plan gives the run's thresholds", True)
    for (ro, dp), v in thr.items():
        chk.rel("thresholds: theta0 rho(t) and theta_z rho_dig(t) from the law against the records", v,
                Z[f"thr_{ro}_{dp}"], TOL_LAW, f"{cf.name} {ro} {dp}")
    return sig, thr


# ----------------------------------------------------------------------------------------
# 6  R0 type against E9 / E3.1
# ----------------------------------------------------------------------------------------
def check_r0(chk, ctx, cf, Z, parts):
    A = ctx.n_eval
    pr = parts.get(cf.name, {}).get("r0", {})
    if ctx.smoke:
        chk.note(f"(note) R0 type, {cf.name}", "not applicable to a smoke run (other sizes than the reference "
                                               f"records); the run's R0 status: {pr.get('status', '?')}")
        return
    chk.flag("R0 (run): status PASS in partial/<configuration>.json", pr.get("status") == "PASS",
             f"{cf.name}: {pr}")
    if cf.stats == "measured":
        p = E9_FORMAL / "records" / f"{cf.name}.npz"
        calp = E9_FORMAL / "calibration.csv"
        if not p.exists() or not calp.exists():
            chk.flag("R0 type: E9 reference records present", False, relpath(p))
            return
        E = np.load(p)
        n = min(A, E["s_eval"].shape[0])
        cr = [r for r in read_csv(calp) if f"{r['variant']}_m{r['m']}_c{r['c']}" == cf.name
              and r["readout"] == "ratio" and r["read_noise"] == "per_time"]
        chk.rel("R0 type: theta0 equals E9's calibration.csv (per_time) within 1e-12",
                float(Z["theta0"]), fnum(cr[0]["theta0"]) if cr else math.nan, 1e-12, cf.name)
        chk.rel("R0 type: ratio scales equal E9's records", Z["s_eval"][:n], E["s_eval"][:n, :, 0], TOL_REL, cf.name)
        for ro in ("ratio", "direct"):
            tag = f"{ro}_per_time"
            chk.rel("R0 type: analog thresholds equal E9's theta0 rho", Z[f"thr_{ro}_analog"],
                    float(E[f"{tag}_theta0"]) * E[f"{tag}_rho"], TOL_REL, f"{cf.name} {ro}")
            chk.exact("R0 type: fault-free band counts per array, group and t equal E9's records (both readouts)",
                      Z[f"cnt_{ro}_analog"][:n].astype(np.int64), E[f"{tag}_cnt_band"][:n].astype(np.int64),
                      f"{cf.name} {ro}")
            chk.exact("R0 type: alarmed inferences equal E9's records", Z[f"any_{ro}_analog"][:n].astype(np.int64),
                      E[f"{tag}_any_band"][:n].astype(np.int64), f"{cf.name} {ro}")
        if n < A:
            chk.flag("R0 type: E9 records cover every evaluation array", False, f"{cf.name}: {n} of {A}")
    else:
        files = {"ratio": E31_FORMAL / "counts" / f"b_s{cf.sig:g}_m{cf.m}_c{cf.c}_ratio.npz",
                 "direct": E31_FORMAL / "counts" / f"b_s{cf.sig:g}_m{cf.m}_c{cf.c}_direct.npz"}
        for ro, p in files.items():
            if not p.exists():
                if ro == "ratio":
                    chk.flag("R0 type: E3.1 ratio-readout record present (a missing one fails)", False, relpath(p))
                else:
                    chk.note(f"(note) R0 type, {cf.name}, direct", f"{relpath(p)} not in E3.1 (not compared)")
                continue
            E = np.load(p)
            n = min(A, E["cnt"].shape[0])
            chk.rel("R0 type: theta0 equals E3.1's within 1e-12", float(Z["theta0"]), float(E["theta0"]), 1e-12,
                    f"{cf.name} {ro}")
            chk.rel("R0 type: analog thresholds equal E3.1's band", Z[f"thr_{ro}_analog"], E["f_band"], TOL_REL,
                    f"{cf.name} {ro}")
            chk.exact("R0 type: fault-free band counts per array, group and t equal E3.1's counts",
                      Z[f"cnt_{ro}_analog"][:n].astype(np.int64), E["cnt"][:n].astype(np.int64), f"{cf.name} {ro}")
            chk.exact("R0 type: alarmed inferences equal E3.1's counts", Z[f"any_{ro}_analog"][:n].astype(np.int64),
                      E["anyc"][:n].astype(np.int64), f"{cf.name} {ro}")


# ----------------------------------------------------------------------------------------
# audit.csv and the run log
# ----------------------------------------------------------------------------------------
def check_audit(chk, tabs, ctx):
    rows = tabs.rows.get("audit.csv", [])
    e91 = ctx.e91
    if rows and "max_diff_over_tol" not in rows[0]:
        chk.flag("audit.csv: column max_diff_over_tol (differences in units of their tolerance) present", False,
                 f"columns {list(rows[0])}")
        return []
    bad = [r for r in rows if not (fnum(r["max_diff_over_tol"]) <= 1.0
                                   and int(float(r["codes_differing"])) <= float(e91.audit_code_share)
                                   * int(float(r["codes_compared"])) and int(float(r["alarm_count_diff"])) == 0)]
    chk.flag("audit.csv: every audited instance within the R1 criteria (difference <= tolerance, codes, counts)",
             not bad and bool(rows), f"{len(bad)} rows, first {bad[0] if bad else ''}")
    return rows


def printed_ok(text, value):
    """A number printed in the log agrees with value to the rounding of its printed digits."""
    m_ = re.fullmatch(r"[-+]?(\d*)\.?(\d*)(?:[eE]([-+]?\d+))?", text or "")
    if not m_ or not np.isfinite(value):
        return False
    unit = 10.0 ** (int(m_.group(3) or 0) - len(m_.group(2)))
    return abs(float(text) - value) <= 0.5 * unit * (1.0 + 1e-9) + 1e-300


def find_log(run, stamp, kind):
    out_root = run.resolve().parent
    root = out_root.parent.parent if out_root.parent.name.lower() == "results" else out_root.parent
    return root / "logs" / kind / f"{kind}_{stamp}.log"


def check_log(chk, log_path, ctx, confs, tabs, cals, sigs, n90t0, audit_rows):
    if not log_path.exists():
        chk.note("(note) run log", f"{relpath(log_path)} not found; the log summaries are not compared")
        return
    text = log_path.read_text(encoding="utf-8")
    m_ = re.search(r"self-tests of the class definitions .*?: (PASS|FAIL)", text)
    chk.flag("run log: self-tests of the class definitions PASS", bool(m_) and m_.group(1) == "PASS",
             m_.group(0) if m_ else "line not found")
    m_ = re.search(r"R0 reproduction of the reference band counts: ([^\n]*)", text)
    ok = bool(m_) and (("not applicable" in m_.group(1)) if ctx.smoke
                       else ("PASS" in m_.group(1) and "FAIL" not in m_.group(1)))
    chk.flag("run log: R0 line (PASS; a smoke run: not applicable)", ok, m_.group(0) if m_ else "line not found")
    m_ = re.search(r"R4 input files unchanged during the run: (PASS|FAIL)", text)
    chk.flag("run log: R4 PASS", bool(m_) and m_.group(1) == "PASS", m_.group(0) if m_ else "line not found")
    for cf in confs:
        cal = cals[cf.name]
        m_ = re.search(rf"INFO {re.escape(cf.name)}: theta0 (\S+) \(", text)
        chk.flag("run log: theta0 per configuration", bool(m_) and printed_ok(m_.group(1), cal["theta0"]),
                 f"{cf.name}: {m_.group(1) if m_ else 'line not found'} vs {cal['theta0']:.12g}")
        m_ = ([None] + list(re.finditer(rf"INFO {re.escape(cf.name)}: (\d+) of (\d+) evaluation arrays", text)))[-1]   # the last one
        chk.flag("run log: every evaluation array done",
                 bool(m_) and int(m_.group(1)) == int(m_.group(2)) == ctx.n_eval,
                 f"{cf.name}: {m_.groups() if m_ else 'line not found'}")
        cq = (1.0 + cf.c ** 2 / cf.m) / 12.0
        shares = {}
        for ro in ("ratio", "direct"):
            Zq = cal["rec"][ro]
            shares[ro] = cq * Zq["q"] ** 2 / sigs[cf.name][ro][0] ** 2
            m_ = re.search(rf"INFO {re.escape(cf.name)}, {ro} readout: ADC (\d+) bits, full scale (\S+), LSB (\S+), "
                           r"theta_z (\S+) \(theta_z q/m (\S+)\), quantization variance (\S+) of sigma", text)
            want = (ctx.bits, Zq["FS"], Zq["q"], Zq["theta_z"], Zq["theta_z"] * Zq["q"] / cf.m, shares[ro])
            ok = bool(m_) and int(m_.group(1)) == ctx.bits and all(printed_ok(x, y) for x, y in
                                                                     zip(m_.groups()[1:], want[1:]))
            chk.flag("run log: ADC line per configuration and readout (bits, FS, LSB, theta_z, theta_z q/m, "
                     "quantization share)", ok, f"{cf.name} {ro}: {m_.groups() if m_ else 'line not found'} vs "
                                                f"{tuple(f'{x:.8g}' for x in want)}")
        m_ = re.search(rf"INFO {re.escape(cf.name)}: quantization variance of the (\d+)-bit datapath (\S+) \(ratio\) "
                       r"and (\S+) \(direct\)", text)
        ok = (bool(m_) and int(m_.group(1)) == ctx.bits and printed_ok(m_.group(2), shares["ratio"])
              and printed_ok(m_.group(3), shares["direct"]))
        chk.flag("run log: quantization variance line per configuration", ok,
                 f"{cf.name}: {m_.groups() if m_ else 'line not found'} vs {shares['ratio']:.6g}, "
                 f"{shares['direct']:.6g}")
        has = re.search(rf"INFO {re.escape(cf.name)}, \S+ readout, \S+ datapath, \S+ level: detected within", text)
        if not has and not cf.is_main:
            chk.note(f"(note) run log, {cf.name}", "no t0 detection lines (the log gives them for the main "
                                                    "configuration)")
            continue
        for ro in ctx.e91.readouts:
            for dp in ctx.e91.datapaths:
                app = [c[0] for c in ctx.classes if applicable(c, ro, dp)]
                for lv in ("group", "array"):
                    for ns in ctx.e91.n_star:
                        m_ = re.search(rf"INFO {re.escape(cf.name)}, {ro} readout, {dp} datapath, {lv} level: detected "
                                       rf"within {int(ns)} inferences at t0 \(window false-alarm rate (\S+)\) for "
                                       r"(\d+) of (\d+) classes(?:: ([^\n]*))?", text)
                        mine = [c for c in app if n90t0[(cf.name, ro, dp, c, lv)] <= int(ns)]
                        if not m_:
                            chk.flag("run log: classes detected within N* at t0 recomputed from the records", False,
                                     f"{cf.name} {ro} {dp} {lv} {ns}: line not found")
                            continue
                        listed = [x.strip() for x in (m_.group(4) or "").split(",")
                                  if x.strip() and x.strip() != "none"]
                        chk.flag("run log: classes detected within N* at t0 recomputed from the records",
                                 float(m_.group(1)) == float(ctx.e91.alpha_window) and int(m_.group(2)) == len(mine)
                                 and int(m_.group(3)) == len(app) and listed == mine,
                                 f"{cf.name} {ro} {dp} {lv} {ns}: log {m_.group(2)} of {m_.group(3)} "
                                 f"({', '.join(listed[:4])}...), recomputed {len(mine)} of {len(app)} "
                                 f"({', '.join(mine[:4])}...)")
    m_ = re.search(r"written: detection.csv \((\d+) rows\), keep.csv \((\d+)\), dmin.csv \((\d+)\), calibration.csv "
                   r"\((\d+)\), fault_free.csv \((\d+)\), audit.csv \((\d+)\)", text)
    want = tuple(str(len(tabs.rows.get(f, []))) for f in ("detection.csv", "keep.csv", "dmin.csv", "calibration.csv",
                                                           "fault_free.csv", "audit.csv"))
    chk.flag("run log: rows written per CSV equal the files", bool(m_) and m_.groups() == want,
             f"{m_.groups() if m_ else 'line not found'} vs {want}")
    m_ = re.search(r"R1 end-to-end audit of the fault arithmetic \((\d+) instances\): largest difference of a group "
                   r"statistic (\S+) of its tolerance .*?largest share of affected codes differing by a rounding tie "
                   r"(\S+) \(tolerance (\S+)\), alarm counts differing beyond the inferences with such a code (\d+): "
                   r"(PASS|FAIL)", text)
    if audit_rows:
        dmax = max(fnum(r["max_diff_over_tol"]) for r in audit_rows)
        smax = max(int(float(r["codes_differing"])) / max(int(float(r["codes_compared"])), 1) for r in audit_rows)
        amax = max(int(float(r["alarm_count_diff"])) for r in audit_rows)
        ok = (bool(m_) and int(m_.group(1)) == len(audit_rows) and printed_ok(m_.group(2), dmax)
              and printed_ok(m_.group(3), smax) and int(m_.group(5)) == amax and m_.group(6) == "PASS")
        chk.flag("run log: R1 audit summary equals audit.csv (instances, largest difference, code share, counts) and "
                 "PASS", ok, f"log {m_.groups() if m_ else 'line not found'}; audit.csv {len(audit_rows)}, {dmax:.3g}, "
                             f"{smax:.2e}, {amax}")


# ----------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="E9.1 (and E5.1 part B) R3 independent check of one run directory.")
    ap.add_argument("--run", required=True, help="run directory, e.g. results/E9.1/<runstamp>")
    ap.add_argument("--n-main", type=int, default=10, help="evaluation arrays re-simulated class by class, main "
                                                          "configuration (a smoke run: every array)")
    ap.add_argument("--n-other", type=int, default=3, help="evaluation arrays re-simulated class by class, every "
                                                           "other configuration (a smoke run: every array)")
    ap.add_argument("--cal", choices=("all", "main"), default="all",
                    help="calibration ensembles rebuilt in full (FS, q, theta_z at every t): every configuration, or "
                         "the main one only (theta0 of the others still rebuilt)")
    ap.add_argument("--base", choices=("all", "resim"), default="all",
                    help="fault-free counts of every evaluation array (all) or of the re-simulated arrays only")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    run = Path(args.run).resolve()
    cj = json.loads((run / "config.json").read_text(encoding="utf-8"))
    ctx = Ctx(cj)
    out_lines = []

    def say(line, keep=False):
        print(line, flush=True)
        if keep:
            out_lines.append(line)

    say(f"# {ctx.kind} R3 independent check of {relpath(run)} (runstamp {cj.get('runstamp', run.name)}, "
        f"smoke={ctx.smoke}; {len(ctx.configs)} configurations, {len(ctx.classes)} classes, {ctx.n_eval} instances, "
        f"N = {ctx.N}, {ctx.bits}-bit ADC)", keep=True)
    chk = Checker()
    check_plan(chk, ctx, cj)
    tabs = Tabs(run)
    check_files(chk, run, tabs, ctx)
    parts = check_partials(chk, run, tabs, ctx)
    confs = [Conf(ctx, r) for r in ctx.configs]
    check_rowsets(chk, tabs, ctx, confs)
    audit_rows = check_audit(chk, tabs, ctx)
    expect = Expect(chk, ctx)
    cals, sigs, n90t0, notes_sim, tie_notes = {}, {}, {}, [], []
    for cf in confs:
        rp = run / "records" / f"{cf.name}.npz"
        if not rp.exists():
            continue
        Z = dict(np.load(rp))
        check_records_shape(chk, ctx, cf, Z)
        full = args.cal == "all" or cf.is_main or ctx.smoke
        tc = time.perf_counter()
        cal = calibrate(ctx, cf, full, say)
        say(f"#   {cf.name}: calibration rebuilt ({'in full' if full else 'theta0'}; {time.perf_counter() - tc:.0f} s)")
        q = {ro: float(Z[f"q_{ro}"]) for ro in ("ratio", "direct")}
        tz = {ro: float(Z[f"theta_z_{ro}"]) for ro in ("ratio", "direct")}
        sig, thr = resolve_law(chk, ctx, cf, Z, float(Z["theta0"]), q, tz)
        sigs[cf.name] = sig
        check_calibration(chk, ctx, cf, Z, cal, sig, tabs, full)
        cal["rec"] = {ro: {"FS": float(Z[f"FS_{ro}"]), "q": q[ro], "theta_z": tz[ro]} for ro in ("ratio", "direct")}
        cals[cf.name] = cal
        n_cls = ctx.n_eval if ctx.smoke else min(ctx.n_eval, args.n_main if cf.is_main else args.n_other)
        tc = time.perf_counter()
        n_base, ties, scratch = resimulate(chk, ctx, cf, Z, thr, q, n_cls, args.base == "all" or ctx.smoke, say, expect)
        say(f"#   {cf.name}: re-simulation done ({time.perf_counter() - tc:.0f} s)")
        notes_sim.append(f"{cf.name}: classes on {n_cls} of {ctx.n_eval}, fault-free counts on {n_base}")
        tie_notes.append(f"{cf.name}: {ties['n']} inferences with a tie, {ties['inst']} instances with a count "
                         f"difference inside them")
        for st in array_states(ctx, cf, 0, "eval", t_count=1):
            expect.on_targets(cf, st)
        check_record_identities(chk, ctx, cf, Z)
        tc = time.perf_counter()
        W = boot_weights(ctx, cf, ctx.n_eval)
        run_k = {(r["readout"], r["datapath"], r["class"], tkey(r["t_rel"]), lv, int(c.rsplit("_", 1)[1])): int(float(r[c]))
                 for r in tabs.rows.get("detection.csv", []) if r["configuration"] == cf.name
                 for lv in ("group", "array") for c in r if c.startswith(f"kstar_{lv}_") and r[c] not in ("", "nan")}
        S = summarize(ctx, cf, Z, W, run_k)
        check_summaries(chk, tabs, ctx, cf, S)
        for (ro, dp, cl, lv), kr in S["keep"].items():
            n90t0[(cf.name, ro, dp, cl, lv)] = kr["n90_t0"]
        chk.note(f"(info) {cf.name}: boundary cases of the count rule",
                 f"{S['near_k']} k* within 1e-9 of the level, {S['near_p']} mean powers within 1e-12 of 0.9, {S['same_k']} k* "
                 "taken from the run on a range of k where the mean tail equals the level")
        say(f"#   {cf.name}: summaries recomputed ({time.perf_counter() - tc:.0f} s)")
        check_r0(chk, ctx, cf, Z, parts)
        del Z
    chk.note("(note) arrays re-simulated", "; ".join(notes_sim))
    chk.note("(info) rounding ties in the re-simulation", "; ".join(tie_notes))
    chk.note("(info) a stuck data device (sa0, sa1, far): largest |dG| (lam |dG| <= c/m where |dG| <= 1)",
             f"{expect.lam_dg:.4f}")
    chk.note("(info) J / c of F4 at the targets (mean over rows and groups of array 0)",
             ", ".join(f"{x:.4f}" for x in expect.J))
    check_log(chk, find_log(run, cj.get("runstamp", run.name), ctx.kind), ctx, confs, tabs, cals, sigs, n90t0,
              audit_rows)

    lines, ok = chk.lines()
    say("#", keep=True)
    for ln in lines:
        say(ln, keep=True)
    say(f"R3 independent check: {'PASS' if ok else 'FAIL'}", keep=True)
    (run / "independent_check.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"# report written to {relpath(run / 'independent_check.txt')} ({time.perf_counter() - t_start:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
