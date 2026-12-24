#!/usr/bin/env python3
"""E12 check R3: an independent check of one E12 run.

Written from experiments/E12/E12_protocol.md and the plan (experiments/E12/E12_config.py and the run's
config.json). The run code of E12 is neither imported nor copied. From the repository it uses the
device model (pcm_drift.devices.MODELS), E9's plan and builders (E9Config, streams, build,
t_grid_of), and E11's plan and law tables (E11Config, build_laws; E11's laws are an input of E12,
not under test). Everything else is written here: the draws and residuals of both read
treatments at every time point, the group defect, the four faults, the column outputs and the
drift compensation, the golden values, the tolerances (exact top-k quantile), verification, the
alarm-then-verify and blind policies, the refresh counts, the tables, the bootstrap, BCa, the
two-sided p value and Holm.

Command line (from the repository root):

    python experiments/E12/independent/e12_check.py --run results/E12/<runstamp> [--arrays N]

Checks:
  1  plan and files: config.json against the plan and the protocol, the input hashes;
  2  tolerances: recomputed from every calibration array against records/arrays.npz (tau) and
     tolerance.csv; the band thresholds and blind periods against the records;
  3  arrays: for a subset of the evaluation arrays (all of a smoke run; --arrays N spread over the
     range, array 0 always included) every record entry recomputed exactly; consistency of the
     records of every array; R0 (a full run) against E11's records;
  4  tables from the records: tolerance.csv, faultfree.csv, verify.csv, refresh.csv (the
     Monte Carlo columns only for finiteness and order), primary.csv;
  5  the lines of the log against the tables.

Readings of the protocol where it leaves a choice:
  - draws are consumed in E11's order: per time point the read of the positive and negative
    devices together, the reference cell read, the inference normals of the groups, then the
    normals of the column outputs; the readback of the programmed devices (positive, then
    negative) is drawn once per array before the time points;
  - the drift compensation of the per-time column outputs uses the summed current of the read
    state, that of the per-inference outputs the noise-free summed current; both are those of the
    fault-free array, also when a fault is present;
  - a stuck device replaces the positive device of row 0 in the read state and in the noise-free
    conductances and removes its read variance; an open column has no current and no noise;
  - blind tests: one phase per array, time point and read treatment, drawn in that order (time
    point outer) from one generator of the array; tests at phase, phase + period, ...;
  - verifications until found (alarm-then-verify): the alarms of the healthy groups up to and
    including the inference of the first verified alarm plus the alarms of group 0 up to it;
  - tolerance: the k largest values with k = n - ceil(q (n - 1)), q = 1 - alpha_v / 17; the
    tolerance is the k-th largest;
  - intervals: integers(0, n, (B, n)) from the seed of the protocol; BCa with the bias from the
    share of replicates below the estimate (half of the ties, clipped to 0.5/B ... 1 - 0.5/B) and
    the acceleration from the leave-one-out values; the two-sided p value is twice the smaller
    tail level at which the BCa endpoint reaches 0 (at least 1/B); Holm step-down.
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
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import NormalDist  # noqa: E402

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]

from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.provenance import present_names, same_version  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E9_measured_statistics import build, streams, t_grid_of  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
from E12_config import COLUMN_TYPES, FAULTS, GOLDEN, READS, REFRESH_WINDOWS, E12Config  # noqa: E402

E11_RUN = REPO / "results" / "E11" / "20261220_1107"
ND = NormalDist()
TOL_TAB = 1e-9
TOL_TAU = 1e-12
SMOKE_FIELDS = ("n_cal", "n_eval", "n_mc", "n_boot")
SMOKE_SIZES = {"n_cal": 20, "n_eval": 30, "n_mc": 50, "n_boot": 200}
SMOKE_NMVM = 400
INPUTS = ["experiments/" + n for n in (
    "E12/E12_verification.py", "E12/E12_config.py", "E12/E12_protocol.md", "E12/independent/e12_check.py",
    "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E10/E10_detection_bound.py", "E10/E10_config.py",
    "E9/E9_measured_statistics.py", "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py",
    "E3/E3_config.py",
    "E1/E1_config.py")]


# ----------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------
class Report:
    """One line per named item: how many values were compared, how many differ, the worst case."""

    def __init__(self):
        self.items = {}

    def _item(self, name, kind, tol=None):
        if name not in self.items:
            self.items[name] = dict(kind=kind, tol=tol, n=0, bad=0, dev=0.0, where="", info="")
        return self.items[name]

    def rel(self, name, mine, ref, tol, where=""):
        it = self._item(name, "rel", tol)
        mine, ref = np.atleast_1d(np.asarray(mine, float)), np.atleast_1d(np.asarray(ref, float))
        if mine.shape != ref.shape:
            it["n"] += 1
            it["bad"] += 1
            it["dev"] = math.inf
            it["where"] = f"{where} shape {mine.shape} vs {ref.shape}"
            return
        both_inf = (mine == ref) & ~np.isfinite(mine)
        with np.errstate(invalid="ignore"):
            d = np.abs(mine - ref) / np.maximum(np.abs(ref), 1e-6)
        d = np.where(both_inf | (mine == ref), 0.0, d)
        d = np.where(np.isnan(d), np.inf, d).ravel()
        it["n"] += d.size
        if d.size == 0:
            return
        nb = int(np.count_nonzero(d > tol))
        it["bad"] += nb
        k = int(np.argmax(d))
        if d[k] > it["dev"] or (nb and not it["where"]):
            it["dev"] = float(d[k])
            it["where"] = f"{where} #{k}".strip()
            it["info"] = f"{mine.ravel()[k]:.12g} vs {ref.ravel()[k]:.12g}"

    def exact(self, name, mine, ref, where=""):
        it = self._item(name, "exact")
        mine, ref = np.atleast_1d(np.asarray(mine)), np.atleast_1d(np.asarray(ref))
        if mine.shape != ref.shape:
            it["n"] += 1
            it["bad"] += 1
            it["where"] = f"{where} shape {mine.shape} vs {ref.shape}"
            return
        neq = (mine != ref).ravel()
        it["n"] += neq.size
        nb = int(neq.sum())
        it["bad"] += nb
        if nb and not it["where"]:
            k = int(np.argmax(neq))
            it["where"] = f"{where} #{k}".strip()
            it["info"] = f"{mine.ravel()[k]} vs {ref.ravel()[k]}"

    def flag(self, name, ok, where=""):
        it = self._item(name, "flag")
        it["n"] += 1
        if not ok:
            it["bad"] += 1
            if not it["where"]:
                it["where"] = str(where)

    def note(self, name, text):
        self._item(name, "note")["info"] = text

    def lines(self):
        out, ok_all = [], True
        width = max([len(k) for k in self.items] + [40])
        for name, it in self.items.items():
            if it["kind"] == "note":
                out.append(f"{name:<{width}}  {it['info']}")
                continue
            ok = it["bad"] == 0 and it["n"] > 0
            ok_all &= ok
            if it["kind"] == "rel":
                val = f"{it['n'] - it['bad']} agree, {it['bad']} of {it['n']} differ, worst {it['dev']:.1e} " \
                      f"(tol {it['tol']:.0e})"
            else:
                val = f"{it['n'] - it['bad']} agree, {it['bad']} of {it['n']} differ"
            tail = ""
            if not ok:
                tail = "  [nothing compared]" if it["n"] == 0 else \
                    f"  [worst at {it['where']}" + (f": {it['info']}" if it["info"] else "") + "]"
            out.append(f"{name:<{width}}  {val:<60} {'ok' if ok else 'DIFFER'}{tail}")
        return out, ok_all


def relpath(p):
    return os.path.relpath(Path(p).resolve(), REPO)


def sha256(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
        return list(rd.fieldnames or []), rows


# ----------------------------------------------------------------------------------------
# one array: draws, residuals, faults, column errors
# ----------------------------------------------------------------------------------------
class Setup:
    def __init__(self, e12, e9, dev, g_min, t_grid):
        self.e12, self.e9, self.dev, self.g_min, self.t_grid = e12, e9, dev, g_min, t_grid
        self.m, self.c = e12.m, e12.c
        self.R, self.C = e9.R, e9.C
        self.K = self.C // self.m
        self.lam = self.c / self.m
        self.N = e9.n_mvm


def targets(S, a, branch):
    """Programming targets (positive, negative) of the weights and their group sums, of array a."""
    R, C, K, m = S.R, S.C, S.K, S.m
    W = np.clip(streams(S.e9, branch, m, S.c, a)[0].normal(0.0, S.e9.w_sigma, (R, C)), -1.0, 1.0)
    U = np.clip(S.lam * W.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
    V = np.concatenate([W, U], axis=1)
    return S.g_min + (1.0 - S.g_min) * np.maximum(V, 0.0), S.g_min + (1.0 - S.g_min) * np.maximum(-V, 0.0)


def farther(tg, g_min):
    """The stuck value: the one of g_min and 1 that is farther from the target."""
    return 1.0 if (tg - g_min) < (1.0 - tg) else g_min


def defect(L, S):
    """Checksum column minus the mean-weighted sum of the data columns of its group, per row and group."""
    R = L.shape[0]
    return L[:, S.C:] - S.lam * L[:, :S.C].reshape(R, S.K, S.m).sum(axis=2)


def array_pass(S, a, branch, with_faults=True):
    """Yield, for every time point of array a: (ti, residuals {read: N x K}, fault residuals
    {(fault, read): N}, column errors {(golden, read): N x (C+K)}, faulty column errors
    {(golden, fault, read): N}, faulty column index {fault: j})."""
    e9, dev, m, c, C, K, R, N, lam = S.e9, S.dev, S.m, S.c, S.C, S.K, S.R, S.N, S.lam
    rd, rr, ri, rin = streams(e9, branch, m, c, a)
    arr = build(e9, dev, S.g_min, m, c, rd, rin, N)
    gt_p, gt_n = targets(S, a, branch)
    rcol = np.random.default_rng(np.random.SeedSequence([S.e12.seed_base, 3, branch, a]))
    rback = np.random.default_rng(np.random.SeedSequence([S.e12.seed_base, 4, branch, a]))
    X = arr["X"]
    XX = X * X
    Gp_b = dev.read(arr["gp"], arr["gp"], 1.0, rback.standard_normal(arr["gp"].shape))
    Gn_b = dev.read(arr["gn"], arr["gn"], 1.0, rback.standard_normal(arr["gn"].shape))
    gold = {"weights": (X @ (gt_p - gt_n), float(gt_p.sum() + gt_n.sum())),
            "readback": (X @ (Gp_b - Gn_b), float(Gp_b.sum() + Gn_b.sum()))}
    stuck_ck, stuck_dt = farther(gt_p[0, C], S.g_min), farther(gt_p[0, 0], S.g_min)
    for ti, t in enumerate(S.t_grid):
        Gp, Gn = dev.drifted(arr["gp"], arr["nup"], t), dev.drifted(arr["gn"], arr["nun"], t)
        e_p, e_n = rr.standard_normal((2,) + Gp.shape)
        Gp_rd, Gn_rd = dev.read(arr["gp"], Gp, t, e_p), dev.read(arr["gn"], Gn, t, e_n)
        rr.standard_normal()                                   # the reference cell of E9's read
        Fr = float(dev.read_factor(t))
        vp = (np.abs(Gp) * dev.q_read(arr["gp"]) * Fr) ** 2
        vn = (np.abs(Gn) * dev.q_read(arr["gn"]) * Fr) ** 2
        z = ri.standard_normal((N, K))
        zc = rcol.standard_normal((N, C + K))

        def parts(Gp_rd_, Gp_, vp_, Gn_rd_=Gn_rd, Gn_=Gn, vn_=vn):
            """Read-state and noise-free column conductance differences and variances of a state."""
            return Gp_rd_ - Gn_rd_, Gp_ - Gn_, vp_ + vn_

        def residual(L_rd, L_nf, vc, col):
            """Residuals of group(s) from a state: per-time and per-inference (group of the column
            index col only when col is given: the columns of group 0)."""
            Vn = vc[:, C:] + lam ** 2 * vc[:, :C].reshape(R, K, m).sum(axis=2)
            r_t = X @ defect(L_rd, S)
            r_i = X @ defect(L_nf, S) + np.sqrt(XX @ Vn) * z
            return r_t, r_i
        L_rd, L_nf, vc = parts(Gp_rd, Gp, vp)
        r_t, r_i = residual(L_rd, L_nf, vc, None)
        res = {"per_time": r_t, "per_inference": r_i}
        out_cols = {"per_time": X @ L_rd, "per_inference": X @ L_nf + np.sqrt(XX @ vc) * zc}
        tot = {"per_time": float(Gp_rd.sum() + Gn_rd.sum()), "per_inference": float(Gp.sum() + Gn.sum())}
        err = {(g_, trt): (gold[g_][1] / tot[trt]) * out_cols[trt] - gold[g_][0] for g_ in GOLDEN for trt in READS}
        rf, ef, fcol = {}, {}, {}
        if with_faults:
            for f_ in FAULTS:
                j = C if f_.startswith("checksum") else 0
                fcol[f_] = j
                if f_.endswith("open"):
                    Lr_f, Ln_f, vc_f = L_rd.copy(), L_nf.copy(), vc.copy()
                    Lr_f[:, j], Ln_f[:, j], vc_f[:, j] = 0.0, 0.0, 0.0
                else:
                    s = stuck_ck if j == C else stuck_dt
                    Gp_rd_f, Gp_f, vp_f = Gp_rd.copy(), Gp.copy(), vp.copy()
                    Gp_rd_f[0, j], Gp_f[0, j], vp_f[0, j] = s, s, 0.0
                    Lr_f, Ln_f, vc_f = parts(Gp_rd_f, Gp_f, vp_f)
                # group 0 only: columns 0..m-1 and its checksum column
                Vn0 = vc_f[:, C] + lam ** 2 * vc_f[:, :m].sum(axis=1)
                rf[(f_, "per_time")] = X @ (Lr_f[:, C] - lam * Lr_f[:, :m].sum(axis=1))
                rf[(f_, "per_inference")] = X @ (Ln_f[:, C] - lam * Ln_f[:, :m].sum(axis=1)) \
                    + np.sqrt(np.maximum(XX @ Vn0, 0.0)) * z[:, 0]
                col = {"per_time": X @ Lr_f[:, j], "per_inference": X @ Ln_f[:, j] + np.sqrt(XX @ vc_f[:, j]) * zc[:, j]}
                for g_ in GOLDEN:
                    for trt in READS:
                        ef[(g_, f_, trt)] = (gold[g_][1] / tot[trt]) * col[trt] - gold[g_][0][:, j]
        yield ti, res, rf, err, ef, fcol


# ----------------------------------------------------------------------------------------
# tolerances, thresholds, refresh counts, evaluation records of one array
# ----------------------------------------------------------------------------------------
def tolerance_counts(e12, e9, S):
    q = 1 - Fraction(repr(e12.alpha_v)) / (S.m + 1)
    out = {}
    for ty, ncol in (("data", S.C), ("checksum", S.K)):
        n = e12.n_cal * S.N * ncol
        pos = q * (n - 1)
        idx = math.ceil(pos)
        out[ty] = (n, n - idx, float(pos - math.floor(pos)))
    return out


def tolerances(S, kcount):
    """tau[(golden, read, ti, type)] from the fault-free calibration arrays: the k-th largest |error|."""
    keep = {}
    for a in range(S.e12.n_cal):
        for ti, res, rf, err, ef, fc in array_pass(S, a, S.e9.branch_cal, with_faults=False):
            for g_ in GOLDEN:
                for trt in READS:
                    ab = np.abs(err[(g_, trt)])
                    for ty, blk in (("data", ab[:, :S.C]), ("checksum", ab[:, S.C:])):
                        key, k = (g_, trt, ti, ty), kcount[ty][1]
                        v = blk.ravel() if key not in keep else np.concatenate([keep[key], blk.ravel()])
                        keep[key] = np.partition(v, v.size - k)[v.size - k:] if v.size > k else v
    return {k_: float(np.sort(v)[::-1][kcount[k_[3]][1] - 1]) for k_, v in keep.items()}


def refresh_counts(S, a, thr0):
    """Alarms at t0 after a refresh: group 0 under each fault and the healthy groups, per read treatment."""
    e12, e9, dev, m, C, K, R, N, lam = S.e12, S.e9, S.dev, S.m, S.C, S.K, S.R, S.N, S.lam
    gt_p, gt_n = targets(S, a, e9.branch_eval)
    rd = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 5, a]))
    xi_p, xi_n, ze_p, ze_n = rd.standard_normal((4, R, C + K))
    gp, gn = dev.program(gt_p, xi_p), dev.program(gt_n, xi_n)
    nup, nun = dev.drift_nu(gt_p, ze_p), dev.drift_nu(gt_n, ze_n)
    rx = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 6, a]))
    X = rx.random((N, R))
    XX = X * X
    Gp, Gn = dev.drifted(gp, nup, 1.0), dev.drifted(gn, nun, 1.0)
    e_p, e_n = rd.standard_normal((2,) + Gp.shape)
    Gp_rd, Gn_rd = dev.read(gp, Gp, 1.0, e_p), dev.read(gn, Gn, 1.0, e_n)
    Fr = float(dev.read_factor(1.0))
    vp = (np.abs(Gp) * dev.q_read(gp) * Fr) ** 2
    vn = (np.abs(Gn) * dev.q_read(gn) * Fr) ** 2
    z = rx.standard_normal((N, K))
    stuck = {"checksum_device_stuck": (C, farther(gt_p[0, C], S.g_min)), "data_device_stuck": (0, farther(gt_p[0, 0], S.g_min))}
    cnt_f = np.zeros((len(FAULTS), len(READS)), np.int64)
    cnt_h = np.zeros(len(READS), np.int64)
    for fi, f_ in enumerate(("healthy",) + FAULTS):
        j = C if f_.startswith("checksum") else 0
        Gp_rd_f, Gp_f, vp_f = Gp_rd.copy(), Gp.copy(), vp.copy()
        Gn_rd_f, Gn_f, vn_f = Gn_rd, Gn, vn
        if f_.endswith("open"):
            Gp_rd_f, Gp_f, vp_f = Gp_rd.copy(), Gp.copy(), vp.copy()
            Gp_rd_f[:, j] = Gp_f[:, j] = vp_f[:, j] = 0.0
            Gn_rd_f, Gn_f, vn_f = Gn_rd.copy(), Gn.copy(), vn.copy()
            Gn_rd_f[:, j] = Gn_f[:, j] = vn_f[:, j] = 0.0
        elif f_.endswith("stuck"):
            jj, s = stuck[f_]
            Gp_rd_f[0, jj], Gp_f[0, jj], vp_f[0, jj] = s, s, 0.0
        vc = vp_f + vn_f
        Vn = vc[:, C:] + lam ** 2 * vc[:, :C].reshape(R, K, m).sum(axis=2)
        r = {"per_time": X @ defect(Gp_rd_f - Gn_rd_f, S),
             "per_inference": X @ defect(Gp_f - Gn_f, S) + np.sqrt(np.maximum(XX @ Vn, 0.0)) * z}
        for ki, trt in enumerate(READS):
            if f_ == "healthy":
                cnt_h[ki] = int((np.abs(r[trt][:, 1:]) > thr0[trt]).sum())
            else:
                cnt_f[fi - 1, ki] = int((np.abs(r[trt][:, 0]) > thr0[trt]).sum())
    return cnt_f, cnt_h


def eval_records(S, a, thr, tau, period):
    """Every record entry of evaluation array a (arrays of the shapes of the stored records, one array)."""
    m, C, K, N = S.m, S.C, S.K, S.N
    nT, nG, nR, nF = len(S.t_grid), len(GOLDEN), len(READS), len(FAULTS)
    o = {"cnt0": np.zeros((nR, nT, K), np.int32), "ver0": np.zeros((nG, nR, nT, K), np.int32),
         "av0": np.zeros((nG, nR, nT, K), np.int32), "nA": np.zeros((nF, nR, nT), np.int32),
         "nV": np.zeros((nG, nF, nR, nT), np.int32), "nAV": np.zeros((nG, nF, nR, nT), np.int32),
         "first_alarm": np.full((nG, nF, nR, nT), -1, np.int32), "ver_until": np.zeros((nG, nF, nR, nT), np.int32),
         "first_blind": np.full((nG, nF, nR, nT), -1, np.int32), "tests_until": np.zeros((nG, nF, nR, nT), np.int32)}
    phase_rng = np.random.default_rng(np.random.SeedSequence([S.e12.seed_base, 8, a]))
    for ti, res, rf, err, ef, fc in array_pass(S, a, S.e9.branch_eval):
        for ki, trt in enumerate(READS):
            alarm = np.abs(res[trt]) > thr[ki, ti]
            o["cnt0"][ki, ti] = alarm.sum(axis=0)
            healthy_cum = np.cumsum(alarm[:, 1:].sum(axis=1))
            per = int(period[ki, ti])
            tests = np.arange(int(phase_rng.integers(per)), N, per)
            alarm_f = {f_: np.abs(rf[(f_, trt)]) > thr[ki, ti] for f_ in FAULTS}
            for fi, f_ in enumerate(FAULTS):
                o["nA"][fi, ki, ti] = alarm_f[f_].sum()
            for gi, g_ in enumerate(GOLDEN):
                tv = np.concatenate([np.full(C, tau[gi, ki, ti, 0]), np.full(K, tau[gi, ki, ti, 1])])
                bad = np.abs(err[(g_, trt)]) > tv
                fail = bad[:, :C].reshape(N, K, m).any(axis=2) | bad[:, C:]
                o["ver0"][gi, ki, ti] = fail.sum(axis=0)
                o["av0"][gi, ki, ti] = (alarm & fail).sum(axis=0)
                for fi, f_ in enumerate(FAULTS):
                    j = fc[f_]
                    g0 = bad[:, list(range(m)) + [C]].copy()          # the 16 data columns and the checksum column
                    g0[:, 0 if j == 0 else m] = np.abs(ef[(g_, f_, trt)]) > tv[j]
                    fail0 = g0.any(axis=1)
                    both = alarm_f[f_] & fail0
                    o["nV"][gi, fi, ki, ti] = fail0.sum()
                    o["nAV"][gi, fi, ki, ti] = both.sum()
                    if both.any():
                        n1 = int(np.flatnonzero(both)[0])
                        o["first_alarm"][gi, fi, ki, ti] = n1
                        o["ver_until"][gi, fi, ki, ti] = healthy_cum[n1] + alarm_f[f_][:n1 + 1].sum()
                    hit = np.flatnonzero(fail0[tests])
                    if hit.size:
                        o["first_blind"][gi, fi, ki, ti] = tests[hit[0]]
                        o["tests_until"][gi, fi, ki, ti] = hit[0] + 1
    return o


# ----------------------------------------------------------------------------------------
# statistics: bootstrap, BCa, p value, Holm
# ----------------------------------------------------------------------------------------
def _bias_acc(boot, est, jack):
    B = len(boot)
    frac = (np.sum(boot < est) + 0.5 * np.sum(boot == est)) / B
    z0 = ND.inv_cdf(min(max(frac, 0.5 / B), 1.0 - 0.5 / B))
    n = len(jack)
    u = (n - 1) * (jack.mean() - jack)
    den = float((u ** 2).sum())
    acc = float((u ** 3).sum()) / (6.0 * den ** 1.5) if den > 0 else 0.0
    return z0, acc


def bca(boot, est, jack, level):
    z0, acc = _bias_acc(boot, est, jack)
    out = []
    for zq in (ND.inv_cdf((1 - level) / 2), ND.inv_cdf((1 + level) / 2)):
        w = z0 + zq
        out.append(float(np.percentile(boot, 100 * ND.cdf(z0 + w / (1.0 - acc * w)))))
    return tuple(out)


def bca_pvalue(boot, est, jack):
    z0, acc = _bias_acc(boot, est, jack)
    B = len(boot)
    p0 = (np.sum(boot < 0.0) + 0.5 * np.sum(boot == 0.0)) / B
    w = ND.inv_cdf(min(max(p0, 0.5 / B), 1.0 - 0.5 / B)) - z0
    if 1.0 + acc * w <= 0.0:
        return 1.0 / B
    lev = ND.cdf(w / (1.0 + acc * w) - z0)
    return float(min(max(2.0 * min(lev, 1.0 - lev), 1.0 / B), 1.0))


def holm_adjust(p):
    p = np.asarray(p, float)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


# ----------------------------------------------------------------------------------------
# tables from the records
# ----------------------------------------------------------------------------------------
def tables(rec, S, thr, period, tau, t_grid, ff_only=False):
    e12, N, K = S.e12, S.N, S.K
    nE, nT = e12.n_eval, len(t_grid)
    ib = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 11])).integers(0, nE, (e12.n_boot, nE))

    def share(x):
        x = x.astype(float)
        return x.mean(), x[ib].mean(axis=1), (x.sum() - x) / (nE - 1)

    t_tau, t_ff, t_v, t_r, shares = [], [], [], [], {}
    for ki, trt in enumerate(READS):
        for ti, t in enumerate(t_grid):
            cnt = rec["cnt0"][ki, :, ti].astype(np.int64)
            per_inf = cnt.sum(axis=1) / N
            ff = {"read": trt, "t_rel": t, "threshold_band": float(thr[ki, ti]), "blind_period": int(period[ki, ti]),
                  "group_fpr": float(cnt.sum() / (nE * N * K)),
                  "verifications_per_1000_mean": float(1000 * per_inf.mean()),
                  "verifications_per_1000_p50": float(1000 * np.median(per_inf)),
                  "verifications_per_1000_p90": float(1000 * np.quantile(per_inf, 0.9)),
                  "verifications_per_1000_max": float(1000 * per_inf.max())}
            for gi, g_ in enumerate(GOLDEN):
                t_tau.append({"golden": g_, "read": trt, "t_rel": t, "tau_data": float(tau[gi, ki, ti, 0]),
                              "tau_checksum": float(tau[gi, ki, ti, 1])})
                ff[f"verification_fails_{g_}"] = float(rec["ver0"][gi, ki, :, ti].astype(np.int64).sum() / (nE * N * K))
                ff[f"alarms_failing_verification_{g_}"] = float(rec["av0"][gi, ki, :, ti].astype(np.int64).sum()
                                                                / max(1, cnt.sum()))
            t_ff.append(ff)
            for fi, f_ in enumerate(FAULTS):
                nA = rec["nA"][fi, ki, :, ti].astype(np.int64)
                for gi, g_ in enumerate(GOLDEN):
                    fa, fb = rec["first_alarm"][gi, fi, ki, :, ti], rec["first_blind"][gi, fi, ki, :, ti]
                    sa, sb = share(fa >= 0), share(fb >= 0)
                    shares[(g_, f_, trt, ti)] = (sa, sb)
                    d = tuple(x - y for x, y in zip(sa, sb))
                    lo_a, hi_a = bca(sa[1], sa[0], sa[2], e12.level)
                    lo_b, hi_b = bca(sb[1], sb[0], sb[2], e12.level)
                    lo_d, hi_d = bca(d[1], d[0], d[2], e12.level)
                    row = {"golden": g_, "read": trt, "t_rel": t, "fault": f_, "inferences": N,
                           "p1": float(nA.sum() / (nE * N)),
                           "verified_given_alarm": float(rec["nAV"][gi, fi, ki, :, ti].astype(np.int64).sum() / max(1, nA.sum())),
                           "verification_fails_any_inference": float(rec["nV"][gi, fi, ki, :, ti].astype(np.int64).sum() / (nE * N)),
                           "found_alarm": float(sa[0]), "found_alarm_lo": lo_a, "found_alarm_hi": hi_a,
                           "found_blind": float(sb[0]), "found_blind_lo": lo_b, "found_blind_hi": hi_b,
                           "found_diff": float(d[0]), "found_diff_lo": lo_d, "found_diff_hi": hi_d}
                    for pol, first, cnt_v, mult in (("alarm", fa, rec["ver_until"][gi, fi, ki, :, ti], 1),
                                                    ("blind", fb, rec["tests_until"][gi, fi, ki, :, ti], K)):
                        ok = first >= 0
                        row[f"time_p50_{pol}"] = float(np.median(first[ok] + 1)) if ok.any() else ""
                        row[f"time_p90_{pol}"] = float(np.quantile(first[ok] + 1, 0.9)) if ok.any() else ""
                        row[f"verifications_p50_{pol}"] = float(np.median(cnt_v[ok].astype(np.int64) * mult)) if ok.any() else ""
                    t_v.append(row)
                p0 = rec["rf"][fi, ki] / N
                h0 = rec["rh"][ki] / (N * (K - 1))
                for kr in REFRESH_WINDOWS:
                    t_r.append({"read": trt, "t_rel": t, "fault": f_, "window": kr,
                                "confirmed_after_refresh": float((1.0 - np.power(1.0 - p0, kr)).mean()),
                                "false_confirmation": float((1.0 - np.power(1.0 - h0, kr)).mean()),
                                "refreshes_per_1000_fault_free": ff["verifications_per_1000_mean"]})
    last = nT - 1
    prim = []
    for pid, g_, f_ in (("P1", "weights", "checksum_column_open"), ("P2", "weights", "checksum_device_stuck"),
                        ("P3", "readback", "data_column_open")):
        sa, sb = shares[(g_, f_, "per_time", last)]
        d = tuple(x - y for x, y in zip(sa, sb))
        lo, hi = bca(d[1], d[0], d[2], e12.level)
        prim.append({"id": pid, "claim": f"share found in {N} inferences, alarm-then-verify minus blind, {f_}, golden {g_}, "
                     f"per_time, t/t0 {t_grid[last]:g}", "estimate": float(d[0]), "lo": lo, "hi": hi,
                     "p": bca_pvalue(d[1], d[0], d[2])})
    sr, sw = shares[("readback", "data_column_open", "per_time", last)][0], shares[("weights", "data_column_open", "per_time", last)][0]
    d = tuple(x - y for x, y in zip(sr, sw))
    lo, hi = bca(d[1], d[0], d[2], e12.level)
    prim.append({"id": "P4", "claim": f"share found in {N} inferences, alarm-then-verify, data_column_open, golden readback "
                 f"minus weights, per_time, t/t0 {t_grid[last]:g}", "estimate": float(d[0]), "lo": lo, "hi": hi,
                 "p": bca_pvalue(d[1], d[0], d[2])})
    for p_, a_ in zip(prim, holm_adjust([p_["p"] for p_ in prim])):
        p_["p_holm"] = float(a_)
    return t_tau, t_ff, t_v, t_r, prim


def compare_table(rep, name, path, expected, cols, keycols, mc_cols=()):
    """Compare a csv file with the expected rows: header, key columns exactly, numbers at TOL_TAB."""
    if not Path(path).exists():
        rep.flag(f"{name}: file present", False, str(path))
        return
    header, rows = read_csv(path)
    rep.exact(f"{name}: header equals the expected columns", np.array(header, dtype=object), np.array(cols, dtype=object))
    rep.exact(f"{name}: number of rows", len(rows), len(expected))
    if len(rows) != len(expected):
        return
    for c_ in cols:
        if c_ in mc_cols:
            continue
        mine = [e[c_] for e in expected]
        got = [r.get(c_, "") for r in rows]
        if c_ in keycols or c_ == "claim":
            conv = (lambda x: float(x)) if c_ in ("t_rel", "inferences", "blind_period", "window") else str
            rep.exact(f"{name}: columns {', '.join(k for k in cols if k in keycols or k == 'claim')}",
                      [conv(x) for x in mine], [conv(x) for x in got], c_)
            continue
        blank_m = np.array([x == "" for x in mine])
        blank_g = np.array([x == "" for x in got])
        rep.exact(f"{name}: empty entries at the same places", blank_m, blank_g, c_)
        keep = np.flatnonzero(~(blank_m | blank_g))
        rep.rel(f"{name}: values of every other column", np.array([float(mine[i]) for i in keep]),
                np.array([float(got[i]) for i in keep]), TOL_TAB, c_)


# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="independent check of an E12 run")
    ap.add_argument("--run", required=True)
    ap.add_argument("--arrays", type=int, default=25, help="evaluation arrays recomputed (a smoke run: all)")
    args = ap.parse_args()
    run = Path(args.run).resolve()
    rep = Report()
    out_lines = []

    def say(s=""):
        print(s, flush=True)
        out_lines.append(s)

    cfgj = json.loads((run / "config.json").read_text(encoding="utf-8"))
    plan = cfgj["plan"]
    smoke = bool(plan["smoke"])
    say(f"# E12 independent check of {relpath(run)} ({'smoke run' if smoke else 'full run'})")

    # ---------------- 1 plan and files
    default = E12Config()
    e9 = E9Config()
    variant = [v for v in E11_VARIANTS if v[0] == default.variant][0]
    dev = MODELS[variant[1]]
    g_min = variant[2]
    t_grid = list(t_grid_of(dev, e9))
    exp = dataclasses.asdict(default)
    if smoke:
        exp.update(SMOKE_SIZES)
        e9 = dataclasses.replace(e9, n_mvm=SMOKE_NMVM)
    e12 = E12Config(**exp)
    rep.flag("plan: e12 section equals E12_config" + (" with the smoke sizes (20 calibration, 30 evaluation arrays, "
             "400 inferences, 50 and 200 draws)" if smoke else ""), plan["e12"] == json.loads(json.dumps(exp)))
    rep.flag("config.json: the configuration is the plan's e12 section", cfgj["config"] == plan["e12"])
    rep.flag("plan: time points t/t0 = 10^0 ... 10^6", plan["t_grid"] == t_grid and t_grid == [10.0 ** i for i in range(7)])
    rep.flag("plan: inferences, faults, read treatments, refresh windows, golden values, smoke flag",
             plan["n_mvm"] == e9.n_mvm and plan["faults"] == list(FAULTS) and plan["reads"] == list(READS)
             and plan["refresh_windows"] == list(REFRESH_WINDOWS) and plan["golden"] == list(GOLDEN))
    rep.flag("plan: protocol constants (alpha_v 1e-3, m 16, c 1, 500 / 1000 arrays, 400 draws, 2000 replicates, "
             "level 0.95, seed 20261238)" if not smoke else "plan: protocol constants not reduced by the smoke run "
             "(alpha_v, m, c, level, seed)",
             (smoke or (e12.n_cal, e12.n_eval, e12.n_mc, e12.n_boot) == (500, 1000, 400, 2000))
             and e12.alpha_v == 1e-3 and (e12.m, e12.c) == (16, 1) and e12.level == 0.95 and e12.seed_base == 20261238
             and e12.variant == "hermes1")
    rep.flag("plan: the arrays are E9's branches 31 (calibration) and 41 (evaluation)",
             (e9.branch_cal, e9.branch_eval) == (31, 41))
    bad, absent, seen = [], [], 0
    hashes = present_names(cfgj["input_sha256"])
    for k, v in hashes.items():
        if k == "experiments/E12/independent/e12_check.py":
            continue                                      # this file: noted at the run, edited since
        seen += 1
        if v is None:
            absent.append(k)
        elif not same_version(REPO, k, v):
            bad.append(k)
    rep.flag(f"input hashes: {seen} files noted (this checker excepted); each hash is that of the file or of a version of it in the history",
             not bad, ", ".join(bad))
    rep.flag("input hashes: E11's calibration.csv and fpr.csv are listed and equal the files",
             all(hashes.get(f"results/E11/20261220_1107/{n}") is not None
                 and hashes.get(f"results/E11/20261220_1107/{n}") == sha256(E11_RUN / n) for n in ("calibration.csv", "fpr.csv")))
    if smoke:
        rep.note("(note) hashes not noted by this run", ", ".join(absent) if absent else "none")
    else:
        rep.flag("input hashes: every file existed at the run", not absent, ", ".join(absent))
    files = ["config.json", "tolerance.csv", "faultfree.csv", "verify.csv", "refresh.csv", "primary.csv", "records/arrays.npz"]
    rep.flag("files written: " + ", ".join(files), all((run / f).exists() for f in files),
             ", ".join(f for f in files if not (run / f).exists()))

    # ---------------- 2 thresholds, periods, tolerances
    S = Setup(e12, e9, dev, g_min, t_grid)
    nE, nT, K, C, N = e12.n_eval, len(t_grid), S.K, S.C, S.N
    Z = np.load(run / "records" / "arrays.npz")
    e9l, e11l = e9, E11Config()
    if smoke:
        e9l = dataclasses.replace(E9Config(), law_rows=40_000)
        e11l = dataclasses.replace(e11l, n_ref_mc=20_000, law_rows=40_000)
    lw = build_laws(0, variant, e9l, e11l, t_grid)
    _, crow = read_csv(E11_RUN / "calibration.csv")
    theta = {r["read"]: float(r["theta"]) for r in crow if r["variant"] == e12.variant and r["class"] == "plain"}
    thr = np.stack([theta[trt] * np.asarray(lw["base"][("band_direct", trt)], float) for trt in READS])
    _, frow = read_csv(E11_RUN / "fpr.csv")
    fpr = {(r["read"], float(r["t_rel"])): float(r["fpr"]) for r in frow
           if r["variant"] == e12.variant and r["rule"] == "band_direct"}
    period = np.array([[max(1, int(round(1.0 / fpr[(trt, t)]))) for t in t_grid] for trt in READS])
    rep.rel("band thresholds (E11's theta0 x base factor) against records thr", thr, Z["thr"], TOL_TAU)
    rep.exact("blind periods round(1 / FPR) from E11's fpr.csv against records period", period, Z["period"])
    rep.exact("time points against records t_rel", np.array(t_grid), Z["t_rel"])

    kcount = tolerance_counts(e12, e9, S)
    near = min(min(f_, 1 - f_) for (_, _, f_) in kcount.values())
    rep.note("(note) tolerance counts", f"top-k sizes data {kcount['data'][1]} of {kcount['data'][0]}, checksum "
             f"{kcount['checksum'][1]} of {kcount['checksum'][0]}" + ("" if near > 1e-6 else "; rank on a rounding boundary"))
    tau_d = tolerances(S, kcount)
    tau = np.array([[[[tau_d[(g_, trt, ti, ty)] for ty in COLUMN_TYPES] for ti in range(nT)] for trt in READS] for g_ in GOLDEN])
    rep.rel(f"tolerances recomputed from {e12.n_cal} calibration arrays against records tau", tau, Z["tau"], TOL_TAU)

    # ---------------- 3 arrays
    keys = ["cnt0", "ver0", "av0", "nA", "nV", "nAV", "first_alarm", "ver_until", "first_blind", "tests_until"]
    if smoke or args.arrays >= nE:
        sel = list(range(nE))
    else:
        sel = sorted(set([0] + [int(round(x)) for x in np.linspace(0, nE - 1, max(args.arrays, 1))]))
    thr0 = {trt: thr[ki, 0] for ki, trt in enumerate(READS)}
    axis = {"cnt0": 1, "ver0": 2, "av0": 2, "nA": 2, "nV": 3, "nAV": 3, "first_alarm": 3, "ver_until": 3,
            "first_blind": 3, "tests_until": 3}
    for a in sel:
        o = eval_records(S, a, Z["thr"], Z["tau"], Z["period"])
        for k_ in keys:
            rep.exact(f"records {k_} of {len(sel)} arrays recomputed", o[k_], np.take(Z[k_], a, axis=axis[k_]), f"array {a}")
        cf, ch = refresh_counts(S, a, thr0)
        rep.exact(f"records rf (alarms at t0 after a refresh, group 0) of {len(sel)} arrays", cf, Z["rf"][:, :, a], f"array {a}")
        rep.exact(f"records rh (healthy groups after a refresh) of {len(sel)} arrays", ch, Z["rh"][:, a], f"array {a}")
    rep.note("(note) arrays recomputed", f"{len(sel)} of {nE}: " + (f"{sel[:12]}" + (" ..." if len(sel) > 12 else "")))

    rec = {k_: Z[k_] for k_ in keys + ["rf", "rh"]}
    rep.flag("records: shapes (reads, arrays, time points, groups; golden values; faults)",
             rec["cnt0"].shape == (len(READS), nE, nT, K) and rec["ver0"].shape == (2, len(READS), nE, nT, K)
             and rec["nA"].shape == (4, len(READS), nE, nT) and rec["nV"].shape == (2, 4, len(READS), nE, nT)
             and rec["rf"].shape == (4, len(READS), nE) and rec["rh"].shape == (len(READS), nE))
    c0 = rec["cnt0"].astype(np.int64)
    ok_c = (rec["av0"].astype(np.int64) <= c0[None]).all() and (rec["av0"] <= rec["ver0"]).all() \
        and (rec["nAV"] <= rec["nA"][None]).all() and (rec["nAV"] <= rec["nV"]).all() and (rec["nV"] <= N).all() \
        and (c0 <= N).all() and (rec["rf"] <= N).all() and (rec["rh"] <= N * (K - 1)).all()
    rep.flag("records of every array: counts bounded (alarms failing verification at most alarms and failures, "
             "counts at most the inferences)", bool(ok_c))
    found = rec["first_alarm"] >= 0
    rep.flag("records of every array: a first time exists exactly when an alarm fails verification, below the inferences",
             bool(((rec["nAV"] > 0) == found).all() and (rec["first_alarm"] < N).all()
                  and (rec["ver_until"][found] >= 1).all() and (rec["ver_until"][~found] == 0).all()))
    fb = rec["first_blind"] >= 0
    per_b = np.broadcast_to(Z["period"][None, None, :, None, :], fb.shape)
    ph = rec["first_blind"] - (rec["tests_until"] - 1) * per_b
    rep.flag("records of every array: blind first times lie on a test grid with one phase per array, time point and read",
             bool(((rec["tests_until"] > 0) == fb).all() and ((ph[fb] >= 0) & (ph[fb] < per_b[fb])).all()
                  and (rec["first_blind"] < N).all()))
    if smoke is False:
        ZE = np.load(E11_RUN / "records" / f"{e12.variant}.npz")
        eq, as_counts = [], []                             # E11 keeps group 0's alarms under a fault as shares of the inferences
        for ki, trt in enumerate(READS):
            eq.append(np.array_equal(rec["cnt0"][ki], ZE[f"{trt}__band_direct__cnt"][:nE]))
            as_counts.append(eq[-1])
            for fi, f_ in enumerate(FAULTS):
                eq.append(np.array_equal(rec["nA"][fi, ki] / N, ZE[f"{trt}__band_direct__det_{f_}"][:nE]))
                as_counts.append(np.array_equal(rec["nA"][fi, ki], ZE[f"{trt}__band_direct__det_{f_}"][:nE]))
        rep.flag(f"R0: the alarm counts of every group, and the alarm shares under every fault, equal E11's records ({len(eq)} comparisons)", all(eq))

    # ---------------- 4 tables
    cols_tau = ["golden", "read", "t_rel", "tau_data", "tau_checksum"]
    cols_ff = ["read", "t_rel", "threshold_band", "blind_period", "group_fpr", "verifications_per_1000_mean",
               "verifications_per_1000_p50", "verifications_per_1000_p90", "verifications_per_1000_max",
               "verification_fails_weights", "alarms_failing_verification_weights", "verification_fails_readback",
               "alarms_failing_verification_readback"]
    cols_v = ["golden", "read", "t_rel", "fault", "inferences", "p1", "verified_given_alarm",
              "verification_fails_any_inference", "found_alarm", "found_alarm_lo", "found_alarm_hi", "found_blind",
              "found_blind_lo", "found_blind_hi", "found_diff", "found_diff_lo", "found_diff_hi", "time_p50_alarm",
              "time_p90_alarm", "verifications_p50_alarm", "time_p50_blind", "time_p90_blind", "verifications_p50_blind"]
    cols_r = ["read", "t_rel", "fault", "window", "confirmed_after_refresh", "false_confirmation", "found_within_inferences",
              "time_p50", "time_p90", "refreshes_until_found_p50", "refreshes_per_1000_fault_free"]
    cols_p = ["id", "claim", "estimate", "lo", "hi", "p", "p_holm"]
    t_tau, t_ff, t_v, t_r, prim = tables(rec, S, Z["thr"], Z["period"], Z["tau"], t_grid)
    # tolerance.csv against my own recomputed tolerances as well (the table above uses the records' tau)
    own_tau = [dict(r, tau_data=float(tau[GOLDEN.index(r["golden"]), READS.index(r["read"]), t_grid.index(r["t_rel"]), 0]),
                    tau_checksum=float(tau[GOLDEN.index(r["golden"]), READS.index(r["read"]), t_grid.index(r["t_rel"]), 1]))
               for r in t_tau]
    compare_table(rep, "tolerance.csv", run / "tolerance.csv", own_tau, cols_tau, ("golden", "read", "t_rel"))
    compare_table(rep, "faultfree.csv", run / "faultfree.csv", t_ff, cols_ff, ("read", "t_rel", "blind_period"))
    compare_table(rep, "verify.csv", run / "verify.csv", t_v, cols_v, ("golden", "read", "t_rel", "fault", "inferences"))
    mc = ("found_within_inferences", "time_p50", "time_p90", "refreshes_until_found_p50")
    compare_table(rep, "refresh.csv", run / "refresh.csv", t_r, cols_r, ("read", "t_rel", "fault", "window"), mc_cols=mc)
    compare_table(rep, "primary.csv", run / "primary.csv", prim, cols_p, ("id",))
    if (run / "refresh.csv").exists():
        _, rr_ = read_csv(run / "refresh.csv")
        vals = {c_: np.array([float(r[c_]) if r.get(c_, "") != "" else np.nan for r in rr_]) for c_ in mc}
        nan50, nan90 = np.isnan(vals["time_p50"]), np.isnan(vals["time_p90"])
        rep.flag("refresh.csv: no empty entries in the Monte Carlo columns; refreshes_until_found_p50 and "
                 "found_within_inferences not NaN", not any(np.isnan(vals[c_]).any() for c_ in
                                                            ("found_within_inferences", "refreshes_until_found_p50")))
        rep.flag("refresh.csv: a NaN time is allowed only where the quantile lies among infinite times (median: "
                 "refreshes_until_found_p50 is inf; 90th percentile: found_within_inferences below 0.9 + 1e-9)",
                 bool(np.isinf(vals["refreshes_until_found_p50"][nan50]).all()
                      and (vals["found_within_inferences"][nan90] < 0.9 + 1e-9).all()))
        rep.note("(note) refresh.csv time columns", f"{int(nan50.sum())} NaN in time_p50 and {int(nan90.sum())} in time_p90 of "
                 f"{len(rr_)} rows (read as infinite)")
        t50 = np.where(nan50, np.inf, vals["time_p50"])
        t90 = np.where(nan90, np.inf, vals["time_p90"])
        rep.flag("refresh.csv: found_within_inferences in [0, 1], time_p50 <= time_p90, refreshes_until_found_p50 >= 1",
                 bool((vals["found_within_inferences"] >= 0).all() and (vals["found_within_inferences"] <= 1).all()
                      and (t50 <= t90).all() and (vals["refreshes_until_found_p50"] >= 1).all()))
    # R1 stated in the protocol: fault-free alarms failing verification
    worst = max(r[f"alarms_failing_verification_{g_}"] for r in t_ff for g_ in GOLDEN)
    rep.note("(note) R1 (fault-free alarms failing verification), largest share over time points, reads and golden values",
             f"{worst:.2e} against alpha_v {e12.alpha_v:g}")

    # ---------------- 5 log
    log_path = REPO / "logs" / "E12" / f"E12_{cfgj['runstamp']}.log"
    if not log_path.exists():
        rep.flag("log: file present", False, relpath(log_path))
    else:
        lg = [re.sub(r"^\[[^\]]*\] \w+ ", "", s.rstrip("\n")) for s in log_path.read_text(encoding="utf-8").splitlines()]
        m0 = re.match(r"E12 run (\S+) starting \(smoke=(\w+)\): (\d+) calibration and (\d+) evaluation arrays, (\d+) "
                      r"inferences, (\d+) time points$", lg[0] if lg else "")
        rep.flag("log: first line equals the plan (run stamp, smoke, arrays, inferences, time points)",
                 bool(m0) and m0.group(1) == cfgj["runstamp"] and (m0.group(2) == "True") == smoke
                 and (int(m0.group(3)), int(m0.group(4)), int(m0.group(5)), int(m0.group(6))) == (e12.n_cal, e12.n_eval, N, nT))
        rep.flag("log: the run finished", bool(lg) and bool(re.match(rf"E12 run {re.escape(cfgj['runstamp'])} finished \(", lg[-1])))
        rep.flag("log: lines for the tolerances and the evaluation arrays",
                 any(s.startswith(f"tolerances from {e12.n_cal} calibration arrays") for s in lg)
                 and any(s.startswith("evaluation arrays done") for s in lg))
        r0 = [s for s in lg if s.startswith("R0:")]
        if smoke:
            rep.flag("R0 (log): not part of a smoke run", not r0)
        else:
            rep.flag(f"R0 (log): the run compared counts under a fault with E11's shares, which gives {all(as_counts)}, as the log says",
                     r0 == [f"R0: alarms of every group and of every fault equal E11's records: {all(as_counts)} (10 comparisons)"])
        rep.flag("R2 (log): array 0 recomputed in the run, alarm and verification counts equal: True",
                 "R2: array 0 recomputed, alarm and verification counts equal: True" in lg)
        exp_ff = [("fault-free %s t/t0 %g: group fpr %.4f, verifications per 1000 inferences %.1f (p90 %.1f), alarms "
                   "failing verification %.2e (weights) and %.2e (readback)")
                  % (r["read"], r["t_rel"], r["group_fpr"], r["verifications_per_1000_mean"], r["verifications_per_1000_p90"],
                     r["alarms_failing_verification_weights"], r["alarms_failing_verification_readback"]) for r in t_ff]
        got_ff = [s for s in lg if s.startswith("fault-free ")]
        rep.flag(f"R4: the {len(exp_ff)} fault-free lines of the log equal faultfree.csv", got_ff == exp_ff,
                 f"{len(got_ff)} lines")
        exp_v = [("%s %s t/t0 %g: p1 %.4f, verified given alarm %.3f, found in %d: %.3f alarm-then-verify, %.3f blind")
                 % (r["golden"], r["fault"], r["t_rel"], r["p1"], r["verified_given_alarm"], N, r["found_alarm"], r["found_blind"])
                 for r in t_v if r["read"] == "per_time"]
        got_v = [s for s in lg if re.match(r"(weights|readback) \w+ t/t0 \S+: p1 ", s)]
        rep.flag(f"R4: the {len(exp_v)} verification lines of the log equal verify.csv (per-time read)", got_v == exp_v,
                 f"{len(got_v)} lines")
        exp_p = [("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f")
                 % (p["id"], p["claim"], p["estimate"], p["lo"], p["hi"], p["p"], p["p_holm"]) for p in prim]
        got_p = [s for s in lg if re.match(r"P\d share found", s)]
        rep.flag("R4: the P1 ... P4 lines of the log equal primary.csv", got_p == exp_p, f"{len(got_p)} lines")

    lines, ok = rep.lines()
    say("#")
    for ln in lines:
        say(ln)
    say(f"R3 independent check: {'PASS' if ok else 'FAIL'}")
    (run / "independent_check.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"# report written to {relpath(run / 'independent_check.txt')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
