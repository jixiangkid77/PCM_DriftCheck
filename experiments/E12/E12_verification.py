#!/usr/bin/env python3
"""E12: what an alarm costs, and how long a fault takes to be found.

E11's main variant (hermes1, g_min 0.05, E9's arrays) with E11's band of the direct readout
(within the false-alarm criterion for both read treatments). An alarm of a group triggers a
verification: the outputs of the group's 16 data columns and its checksum column for the same
inference are compared with their golden values (the stored weights times the input, or a readback
of the programmed devices times the input), after the array's drift compensation by its summed
current. The tolerance of a column is set on
fault-free calibration arrays, per time point, read treatment and column type, so that a fault-free
group fails verification with probability at most alpha_v. Policies:
  - alarm-then-verify: a fault is found at the first inference whose alarm is verified;
  - blind periodic testing with the same verification budget (the fault-free alarm rate of an
    array), one group per test in turn;
  - refresh as a change test: an alarm reprograms the array and the group is watched for k
    inferences at t0; a fault is found when one of them alarms.
Faults are E11's four faults of group 0 (sites and stuck values as in E11), present from the time
point at which they are evaluated; the time to find one is counted in inferences at that age, over
the inferences of every array (alarm-then-verify and blind), or from a model of independent
inferences per array (refresh).

Run from the project root:

    python experiments/E12/E12_verification.py              (full run)
    python experiments/E12/E12_verification.py --smoke      (pipeline check)

Outputs per run: results/E12/<runstamp>/{config.json, tolerance.csv, faultfree.csv, verify.csv,
refresh.csv, primary.csv, records/arrays.npz}, logs/E12/E12_<runstamp>.log.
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

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402

from E3_1_backtest_scale import LIB_MODULES, bca_interval  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E9_measured_statistics import build, group_defect, streams, t_grid_of  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import bca_p, build_laws  # noqa: E402
from E12_config import COLUMN_TYPES, FAULTS, GOLDEN, READS, REFRESH_WINDOWS, E12Config  # noqa: E402

E11_RUN = ROOT / "results" / "E11" / "20261220_1107"


def far(tg, g_min):
    return 1.0 if tg - g_min < 1.0 - tg else g_min


def array_states(e9, dev, g_min, m, c, a, branch, t_grid, rcol, rback):
    """Per time point: the residuals of both read treatments (E11's draws, in E11's order), the
    quantities of the faults of group 0, and the column errors against both golden values (the
    stored weights; a readback of the programmed devices, read once at t0 with its own noise)."""
    R, C, K = e9.R, e9.C, e9.C // m
    lam = c / m
    rd, rr, ri, rin = streams(e9, branch, m, c, a)
    W = np.clip(streams(e9, branch, m, c, a)[0].normal(0.0, e9.w_sigma, (R, C)), -1.0, 1.0)
    arr = build(e9, dev, g_min, m, c, rd, rin, e9.n_mvm)
    U = np.clip(lam * W.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
    V = np.concatenate([W, U], axis=1)
    gt_p = g_min + (1.0 - g_min) * np.maximum(V, 0.0)
    gt_n = g_min + (1.0 - g_min) * np.maximum(-V, 0.0)
    X = arr["X"]
    XX = X * X
    Gp_b = dev.read(arr["gp"], arr["gp"], 1.0, rback.standard_normal(arr["gp"].shape))
    Gn_b = dev.read(arr["gn"], arr["gn"], 1.0, rback.standard_normal(arr["gn"].shape))
    gold = {"weights": (X @ (gt_p - gt_n), float((gt_p + gt_n).sum())),
            "readback": (X @ (Gp_b - Gn_b), float((Gp_b + Gn_b).sum()))}
    s_ck, s_dt = far(gt_p[0, C], g_min), far(gt_p[0, 0], g_min)
    for ti, t in enumerate(t_grid):
        Gp = dev.drifted(arr["gp"], arr["nup"], t)
        Gn = dev.drifted(arr["gn"], arr["nun"], t)
        L_off = Gp - Gn
        D_off = group_defect(L_off, m, c, C)
        e_p, e_n = rr.standard_normal((2,) + Gp.shape)
        Gp_rd = dev.read(arr["gp"], Gp, t, e_p)
        Gn_rd = dev.read(arr["gn"], Gn, t, e_n)
        L = Gp_rd - Gn_rd
        D = group_defect(L, m, c, C)
        Fr = float(dev.read_factor(t))
        vp_ = (np.abs(Gp) * dev.q_read(arr["gp"]) * Fr) ** 2
        vn_ = (np.abs(Gn) * dev.q_read(arr["gn"]) * Fr) ** 2
        vc = vp_ + vn_
        Vn = vc[:, C:] + lam ** 2 * vc[:, :C].reshape(-1, K, m).sum(axis=2)
        z = ri.standard_normal((X.shape[0], K))
        rr.standard_normal()                       # reference cell read, kept for E11's stream
        zc = rcol.standard_normal((X.shape[0], C + K))
        r = {"per_time": X @ D, "per_inference": X @ D_off + np.sqrt(XX @ Vn) * z}
        # faults of group 0 (E11's definitions): row-defect changes (per time, noise-free, variance)
        d0 = np.zeros(R)
        fd = {"checksum_column_open": (-L[:, C], -L_off[:, C], -vc[:, C]),
              "data_column_open": (lam * L[:, 0], lam * L_off[:, 0], -lam ** 2 * vc[:, 0])}
        a1, b1, v1 = d0.copy(), d0.copy(), d0.copy()
        a1[0], b1[0], v1[0] = s_ck - Gp_rd[0, C], s_ck - Gp[0, C], -vp_[0, C]
        fd["checksum_device_stuck"] = (a1, b1, v1)
        a2, b2, v2 = d0.copy(), d0.copy(), d0.copy()
        a2[0], b2[0], v2[0] = -lam * (s_dt - Gp_rd[0, 0]), -lam * (s_dt - Gp[0, 0]), -lam ** 2 * vp_[0, 0]
        fd["data_device_stuck"] = (a2, b2, v2)
        rf = {}
        for f_ in FAULTS:
            a_, b_, v_ = fd[f_]
            rf[(f_, "per_time")] = X @ (D[:, 0] + a_)
            rf[(f_, "per_inference")] = X @ (D_off[:, 0] + b_) + np.sqrt(np.maximum(XX @ (Vn[:, 0] + v_), 0.0)) * z[:, 0]
        # column outputs, drift compensated by the summed current, against the golden values
        tot = {"per_time": float((Gp_rd + Gn_rd).sum()), "per_inference": float((Gp + Gn).sum())}
        y = {"per_time": X @ L, "per_inference": X @ L_off + np.sqrt(XX @ vc) * zc}
        E = {(g_, trt): (gold[g_][1] / tot[trt]) * y[trt] - gold[g_][0] for g_ in GOLDEN for trt in READS}
        # faulty columns of group 0: (column, per-time output, per-inference output)
        Lf0, vf0 = L_off[:, 0].copy(), vc[:, 0].copy()
        Lf0[0], vf0[0] = s_dt - Gn[0, 0], vn_[0, 0]
        LfC, vfC = L_off[:, C].copy(), vc[:, C].copy()
        LfC[0], vfC[0] = s_ck - Gn[0, C], vn_[0, C]
        zero = np.zeros(X.shape[0])
        fcol = {"checksum_column_open": (C, zero, zero), "data_column_open": (0, zero, zero),
                "checksum_device_stuck": (C, y["per_time"][:, C] + X[:, 0] * (s_ck - Gp_rd[0, C]),
                                          X @ LfC + np.sqrt(XX @ vfC) * zc[:, C]),
                "data_device_stuck": (0, y["per_time"][:, 0] + X[:, 0] * (s_dt - Gp_rd[0, 0]),
                                      X @ Lf0 + np.sqrt(XX @ vf0) * zc[:, 0])}
        Ef = {(g_, f_, trt): (gold[g_][1] / tot[trt]) * fcol[f_][1 if trt == "per_time" else 2]
              - gold[g_][0][:, fcol[f_][0]] for g_ in GOLDEN for f_ in FAULTS for trt in READS}
        yield ti, t, r, rf, E, Ef, {f_: fcol[f_][0] for f_ in FAULTS}


def refreshed(e9, dev, g_min, m, c, a, e12, thr0):
    """Alarms at t0 after a refresh (new programming and drift draws, new inputs): of group 0 under
    every fault and of the healthy groups 1 ... K-1, per read treatment."""
    R, C, K = e9.R, e9.C, e9.C // m
    lam = c / m
    W = np.clip(streams(e9, e9.branch_eval, m, c, a)[0].normal(0.0, e9.w_sigma, (R, C)), -1.0, 1.0)
    U = np.clip(lam * W.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
    V = np.concatenate([W, U], axis=1)
    gt_p = g_min + (1.0 - g_min) * np.maximum(V, 0.0)
    gt_n = g_min + (1.0 - g_min) * np.maximum(-V, 0.0)
    rd = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 5, a]))
    xi_p, xi_n, ze_p, ze_n = rd.standard_normal((4, R, C + K))
    gp, gn = dev.program(gt_p, xi_p), dev.program(gt_n, xi_n)
    nup, nun = dev.drift_nu(gt_p, ze_p), dev.drift_nu(gt_n, ze_n)
    rx = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 6, a]))
    X = rx.random((e9.n_mvm, R))
    XX = X * X
    t = 1.0
    Gp, Gn = dev.drifted(gp, nup, t), dev.drifted(gn, nun, t)
    e_p, e_n = rd.standard_normal((2,) + Gp.shape)
    Gp_rd, Gn_rd = dev.read(gp, Gp, t, e_p), dev.read(gn, Gn, t, e_n)
    L_off, L = Gp - Gn, Gp_rd - Gn_rd
    D_off, D = group_defect(L_off, m, c, C), group_defect(L, m, c, C)
    Fr = float(dev.read_factor(t))
    vp_ = (np.abs(Gp) * dev.q_read(gp) * Fr) ** 2
    vc = vp_ + (np.abs(Gn) * dev.q_read(gn) * Fr) ** 2
    Vn = vc[:, C:] + lam ** 2 * vc[:, :C].reshape(-1, K, m).sum(axis=2)
    z = rx.standard_normal((X.shape[0], K))
    r = {"per_time": X @ D, "per_inference": X @ D_off + np.sqrt(XX @ Vn) * z}
    s_ck, s_dt = far(gt_p[0, C], g_min), far(gt_p[0, 0], g_min)
    d0 = np.zeros(R)
    fd = {"checksum_column_open": (-L[:, C], -L_off[:, C], -vc[:, C]),
          "data_column_open": (lam * L[:, 0], lam * L_off[:, 0], -lam ** 2 * vc[:, 0])}
    a1, b1, v1 = d0.copy(), d0.copy(), d0.copy()
    a1[0], b1[0], v1[0] = s_ck - Gp_rd[0, C], s_ck - Gp[0, C], -vp_[0, C]
    fd["checksum_device_stuck"] = (a1, b1, v1)
    a2, b2, v2 = d0.copy(), d0.copy(), d0.copy()
    a2[0], b2[0], v2[0] = -lam * (s_dt - Gp_rd[0, 0]), -lam * (s_dt - Gp[0, 0]), -lam ** 2 * vp_[0, 0]
    fd["data_device_stuck"] = (a2, b2, v2)
    out_f = np.zeros((len(FAULTS), len(READS)), np.int64)
    out_h = np.zeros(len(READS), np.int64)
    for ki, trt in enumerate(READS):
        out_h[ki] = int((np.abs(r[trt][:, 1:]) > thr0[trt]).sum())
        for fi, f_ in enumerate(FAULTS):
            a_, b_, v_ = fd[f_]
            if trt == "per_time":
                rf = X @ (D[:, 0] + a_)
            else:
                rf = X @ (D_off[:, 0] + b_) + np.sqrt(np.maximum(XX @ (Vn[:, 0] + v_), 0.0)) * z[:, 0]
            out_f[fi, ki] = int((np.abs(rf) > thr0[trt]).sum())
    return out_f, out_h


def top_k_merge(keep, vals, k):
    v = np.concatenate([keep, vals]) if keep is not None else vals
    if v.size > k:
        v = np.partition(v, v.size - k)[v.size - k:]
    return v


def quantile_on_grid(Fm, grid, level):
    """Smallest n on the log grid where the mean CDF reaches level (log-linear interpolation);
    rows of Fm are replicates. n_max where it is never reached (censored)."""
    Fm = np.atleast_2d(Fm)
    hit = Fm >= level
    idx = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    out = np.full(Fm.shape[0], grid[-1])
    ok = idx > 0
    i = idx[ok]
    f0, f1 = Fm[ok, i - 1], Fm[ok, i]
    w = (level - f0) / np.where(f1 > f0, f1 - f0, 1.0)
    out[ok] = np.exp(np.log(grid[i - 1]) + w * (np.log(grid[i]) - np.log(grid[i - 1])))
    out[idx == 0] = grid[0]
    return out


def file_hashes(paths):
    return {str(p.relative_to(ROOT)): (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None)
            for p in paths}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def holm(p):
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r_, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r_) * p[i]))
        adj[i] = run
    return adj


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E12")
    args = ap.parse_args()
    e12, e9, e11 = E12Config(), E9Config(), E11Config()
    variant = [v for v in E11_VARIANTS if v[0] == e12.variant][0]
    dev = MODELS[variant[1]]
    g_min = variant[2]
    t_grid = list(t_grid_of(dev, e9))
    if args.smoke:
        e12 = dataclasses.replace(e12, n_cal=20, n_eval=30, n_mc=50, n_boot=200)
        e9 = dataclasses.replace(e9, n_mvm=400)
    m, c = e12.m, e12.c
    C, K = e9.C, e9.C // m
    N = e9.n_mvm
    inputs = [ROOT / "experiments" / n for n in (
        "E12/E12_verification.py", "E12/E12_config.py", "E12/E12_protocol.md", "E12/independent/e12_check.py",
        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E10/E10_detection_bound.py", "E10/E10_config.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py",
        "E3/E3_config.py",
        "E1/E1_config.py")] + [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices",
        "measured_model")] \
        + [E11_RUN / "calibration.csv", E11_RUN / "fpr.csv"]
    h0 = file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E12: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    paths = io_utils.resolve_paths(args.out, exp="E12", suffix="_smoke" if args.smoke else "")
    run_dir, runstamp = paths.run_dir, paths.runstamp
    log = io_utils.get_logger("E12", paths.logs / f"E12_{runstamp}.log")
    plan = {"e12": dataclasses.asdict(e12), "t_grid": t_grid, "n_mvm": N, "faults": list(FAULTS), "reads": list(READS),
            "refresh_windows": list(REFRESH_WINDOWS), "golden": list(GOLDEN), "smoke": args.smoke}
    snap = io_utils.config_snapshot(e12, vars(args), {"runstamp": runstamp, "plan": json.loads(json.dumps(plan)),
                                                      "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
    for k_ in ("python", "numpy", "platform"):
        snap.pop(k_, None)
    io_utils.save_json(snap, run_dir / "config.json")
    log.info("E12 run %s starting (smoke=%s): %d calibration and %d evaluation arrays, %d inferences, %d time points",
             runstamp, args.smoke, e12.n_cal, e12.n_eval, N, len(t_grid))
    t_start = time.perf_counter()
    e9l, e11l = e9, e11
    if args.smoke:
        e9l = dataclasses.replace(E9Config(), law_rows=40_000)
        e11l = dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
    lw = build_laws(0, variant, e9l, e11l, t_grid)
    theta = {}
    with open(E11_RUN / "calibration.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["variant"] == e12.variant and row["class"] == "plain":
                theta[row["read"]] = float(row["theta"])
    thr = {trt: theta[trt] * np.asarray(lw["base"][("band_direct", trt)], float) for trt in READS}
    nT = len(t_grid)

    # blind testing: the faulty group is tested every 1 / fpr inferences (fpr: E11's group rate of the band)
    fpr_e11 = {}
    with open(E11_RUN / "fpr.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["variant"] == e12.variant and row["rule"] == "band_direct":
                fpr_e11[(row["read"], float(row["t_rel"]))] = float(row["fpr"])
    period = {(trt, ti): max(1, int(round(1.0 / fpr_e11[(trt, t)]))) for trt in READS for ti, t in enumerate(t_grid)}

    # verification tolerance from fault-free calibration arrays
    q = 1.0 - e12.alpha_v / (m + 1)
    n_tot = {"data": e12.n_cal * N * C, "checksum": e12.n_cal * N * K}
    k_top = {ty: n_tot[ty] - int(math.ceil(q * (n_tot[ty] - 1))) for ty in COLUMN_TYPES}
    keep = {(g_, trt, ti, ty): None for g_ in GOLDEN for trt in READS for ti in range(nT) for ty in COLUMN_TYPES}
    for a in range(e12.n_cal):
        rcol = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 3, e9.branch_cal, a]))
        rback = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 4, e9.branch_cal, a]))
        for ti, t, r, rf, E, Ef, _ in array_states(e9, dev, g_min, m, c, a, e9.branch_cal, t_grid, rcol, rback):
            for g_ in GOLDEN:
                for trt in READS:
                    ab = np.abs(E[(g_, trt)])
                    keep[(g_, trt, ti, "data")] = top_k_merge(keep[(g_, trt, ti, "data")], ab[:, :C].ravel(), k_top["data"])
                    keep[(g_, trt, ti, "checksum")] = top_k_merge(keep[(g_, trt, ti, "checksum")], ab[:, C:].ravel(),
                                                                  k_top["checksum"])
    tau = {k_: float(np.sort(v_)[v_.size - k_top[k_[3]]]) for k_, v_ in keep.items()}
    del keep
    log.info("tolerances from %d calibration arrays (%.0f s)", e12.n_cal, time.perf_counter() - t_start)

    # evaluation arrays
    nE, nG, nR, nF = e12.n_eval, len(GOLDEN), len(READS), len(FAULTS)
    rec = {"cnt0": np.zeros((nR, nE, nT, K), np.int32),                  # fault-free alarms per group
           "ver0": np.zeros((nG, nR, nE, nT, K), np.int32),              # fault-free verification failures
           "av0": np.zeros((nG, nR, nE, nT, K), np.int32),               # fault-free alarms that fail verification
           "nA": np.zeros((nF, nR, nE, nT), np.int32),                   # alarms of the faulty group
           "nV": np.zeros((nG, nF, nR, nE, nT), np.int32),               # failed verifications (any inference)
           "nAV": np.zeros((nG, nF, nR, nE, nT), np.int32),              # alarms that fail verification
           "first_alarm": np.full((nG, nF, nR, nE, nT), -1, np.int32),   # first verified alarm (inference index)
           "ver_until": np.zeros((nG, nF, nR, nE, nT), np.int32),        # verifications up to it (all groups)
           "first_blind": np.full((nG, nF, nR, nE, nT), -1, np.int32),   # first failed blind test
           "tests_until": np.zeros((nG, nF, nR, nE, nT), np.int32),      # blind tests of the faulty group up to it
           "rf": np.zeros((nF, nR, nE), np.int32),                       # alarms at t0 after a refresh
           "rh": np.zeros((nR, nE), np.int32)}                           # healthy groups after a refresh
    t_eval = time.perf_counter()
    for a in range(nE):
        rcol = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 3, e9.branch_eval, a]))
        rback = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 4, e9.branch_eval, a]))
        rph = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 8, a]))
        for ti, t, r, rf, E, Ef, fc in array_states(e9, dev, g_min, m, c, a, e9.branch_eval, t_grid, rcol, rback):
            for ki, trt in enumerate(READS):
                A0 = np.abs(r[trt]) > thr[trt][ti]
                rec["cnt0"][ki, a, ti] = A0.sum(axis=0)
                healthy_cum = np.cumsum(A0[:, 1:].sum(axis=1))
                Af = {f_: np.abs(rf[(f_, trt)]) > thr[trt][ti] for f_ in FAULTS}
                for fi, f_ in enumerate(FAULTS):
                    rec["nA"][fi, ki, a, ti] = int(Af[f_].sum())
                per_ = period[(trt, ti)]
                tests = np.arange(int(rph.integers(per_)), N, per_)
                for gi, g_ in enumerate(GOLDEN):
                    tv = np.concatenate([np.full(C, tau[(g_, trt, ti, "data")]), np.full(K, tau[(g_, trt, ti, "checksum")])])
                    viol = np.abs(E[(g_, trt)]) > tv[None, :]
                    Vg = viol[:, :C].reshape(-1, K, m).any(axis=2) | viol[:, C:]
                    rec["ver0"][gi, ki, a, ti] = Vg.sum(axis=0)
                    rec["av0"][gi, ki, a, ti] = (A0 & Vg).sum(axis=0)
                    for fi, f_ in enumerate(FAULTS):
                        v0 = viol[:, list(range(m)) + [C]].copy()
                        j = fc[f_]
                        v0[:, 0 if j == 0 else m] = np.abs(Ef[(g_, f_, trt)]) > tv[j]
                        Vf = v0.any(axis=1)
                        AV = Af[f_] & Vf
                        rec["nV"][gi, fi, ki, a, ti] = int(Vf.sum())
                        rec["nAV"][gi, fi, ki, a, ti] = int(AV.sum())
                        if AV.any():
                            n1 = int(AV.argmax())
                            rec["first_alarm"][gi, fi, ki, a, ti] = n1
                            rec["ver_until"][gi, fi, ki, a, ti] = int(healthy_cum[n1] + Af[f_][:n1 + 1].sum())
                        hits = Vf[tests]
                        if hits.any():
                            j1 = int(hits.argmax())
                            rec["first_blind"][gi, fi, ki, a, ti] = int(tests[j1])
                            rec["tests_until"][gi, fi, ki, a, ti] = j1 + 1
        of, oh = refreshed(e9, dev, g_min, m, c, a, e12, {trt: thr[trt][0] for trt in READS})
        rec["rf"][:, :, a] = of
        rec["rh"][:, a] = oh
        if (a + 1) % 100 == 0:
            log.info("evaluation arrays %d of %d (%.0f s)", a + 1, nE, time.perf_counter() - t_eval)
    tmp = run_dir / "records" / "arrays.tmp.npz"
    tmp.parent.mkdir(exist_ok=True)
    np.savez_compressed(tmp, **rec, t_rel=np.asarray(t_grid), thr=np.stack([thr[trt] for trt in READS]),
                        period=np.array([[period[(trt, ti)] for ti in range(nT)] for trt in READS]),
                        tau=np.array([[[[tau[(g_, trt, ti, ty)] for ty in COLUMN_TYPES] for ti in range(nT)]
                                       for trt in READS] for g_ in GOLDEN]))
    tmp.replace(run_dir / "records" / "arrays.npz")
    log.info("evaluation arrays done (%.0f s)", time.perf_counter() - t_eval)

    # R0: alarms equal E11's records (the first n_eval arrays)
    if not args.smoke:
        Z = np.load(E11_RUN / "records" / f"{e12.variant}.npz")
        r0 = []
        for ki, trt in enumerate(READS):
            r0.append(np.array_equal(rec["cnt0"][ki], Z[f"{trt}__band_direct__cnt"][:nE]))
            for fi, f_ in enumerate(FAULTS):
                r0.append(np.array_equal(rec["nA"][fi, ki], Z[f"{trt}__band_direct__det_{f_}"][:nE]))
        log.info("R0: alarms of every group and of every fault equal E11's records: %s (%d comparisons)", all(r0), len(r0))

    # R2: one array again
    rcol = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 3, e9.branch_eval, 0]))
    rback = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 4, e9.branch_eval, 0]))
    again = []
    for ti, t, r, rf, E, Ef, fc in array_states(e9, dev, g_min, m, c, 0, e9.branch_eval, t_grid, rcol, rback):
        for ki, trt in enumerate(READS):
            again.append(np.array_equal((np.abs(r[trt]) > thr[trt][ti]).sum(axis=0), rec["cnt0"][ki, 0, ti]))
            tv = np.concatenate([np.full(C, tau[("weights", trt, ti, "data")]), np.full(K, tau[("weights", trt, ti, "checksum")])])
            Vg = (np.abs(E[("weights", trt)]) > tv[None, :])
            Vg = Vg[:, :C].reshape(-1, K, m).any(axis=2) | Vg[:, C:]
            again.append(np.array_equal(Vg.sum(axis=0), rec["ver0"][0, ki, 0, ti]))
    log.info("R2: array 0 recomputed, alarm and verification counts equal: %s", all(again))

    # tables
    ib = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 11])).integers(0, nE, (e12.n_boot, nE))
    rmc = np.random.default_rng(np.random.SeedSequence([e12.seed_base, 7]))

    def share(x):
        """Share of arrays with x true: estimate, bootstrap replicates, jackknife."""
        x = x.astype(float)
        return float(x.mean()), x[ib].mean(axis=1), (x.sum() - x) / (nE - 1)

    rows_tau, rows_ff, rows_v, rows_r = [], [], [], []
    keep_s = {}
    for ki, trt in enumerate(READS):
        for ti, t in enumerate(t_grid):
            budget = rec["cnt0"][ki, :, ti].sum(axis=1) / N                     # verifications per inference per array
            ff = {"read": trt, "t_rel": t, "threshold_band": float(thr[trt][ti]), "blind_period": period[(trt, ti)],
                  "group_fpr": float(rec["cnt0"][ki, :, ti].sum() / (nE * N * K)),
                  "verifications_per_1000_mean": float(1000 * budget.mean()),
                  "verifications_per_1000_p50": float(1000 * np.median(budget)),
                  "verifications_per_1000_p90": float(1000 * np.quantile(budget, 0.9)),
                  "verifications_per_1000_max": float(1000 * budget.max())}
            for gi, g_ in enumerate(GOLDEN):
                rows_tau.append({"golden": g_, "read": trt, "t_rel": t, "tau_data": tau[(g_, trt, ti, "data")],
                                 "tau_checksum": tau[(g_, trt, ti, "checksum")]})
                ff[f"verification_fails_{g_}"] = float(rec["ver0"][gi, ki, :, ti].sum() / (nE * N * K))
                ff[f"alarms_failing_verification_{g_}"] = float(rec["av0"][gi, ki, :, ti].sum()
                                                                / max(1, rec["cnt0"][ki, :, ti].sum()))
            rows_ff.append(ff)
            for fi, f_ in enumerate(FAULTS):
                nA = rec["nA"][fi, ki, :, ti]
                for gi, g_ in enumerate(GOLDEN):
                    fa = rec["first_alarm"][gi, fi, ki, :, ti]
                    fb = rec["first_blind"][gi, fi, ki, :, ti]
                    sa, sb = share(fa >= 0), share(fb >= 0)
                    keep_s[(g_, f_, trt, ti)] = (sa, sb)
                    lo_a, hi_a = bca_interval(sa[1], sa[0], [sa[2]], e12.level)
                    lo_b, hi_b = bca_interval(sb[1], sb[0], [sb[2]], e12.level)
                    d = (sa[0] - sb[0], sa[1] - sb[1], sa[2] - sb[2])
                    lo_d, hi_d = bca_interval(d[1], d[0], [d[2]], e12.level)
                    row = {"golden": g_, "read": trt, "t_rel": t, "fault": f_, "inferences": N,
                           "p1": float(nA.sum() / (nE * N)),
                           "verified_given_alarm": float(rec["nAV"][gi, fi, ki, :, ti].sum() / max(1, nA.sum())),
                           "verification_fails_any_inference": float(rec["nV"][gi, fi, ki, :, ti].sum() / (nE * N)),
                           "found_alarm": sa[0], "found_alarm_lo": lo_a, "found_alarm_hi": hi_a,
                           "found_blind": sb[0], "found_blind_lo": lo_b, "found_blind_hi": hi_b,
                           "found_diff": d[0], "found_diff_lo": lo_d, "found_diff_hi": hi_d}
                    for pol, first, cnt in (("alarm", fa, rec["ver_until"][gi, fi, ki, :, ti]),
                                            ("blind", fb, rec["tests_until"][gi, fi, ki, :, ti])):
                        ok = first >= 0
                        row[f"time_p50_{pol}"] = float(np.median(first[ok] + 1)) if ok.any() else ""
                        row[f"time_p90_{pol}"] = float(np.quantile(first[ok] + 1, 0.9)) if ok.any() else ""
                        row[f"verifications_p50_{pol}"] = float(np.median(cnt[ok] * (1 if pol == "alarm" else K))) \
                            if ok.any() else ""
                    rows_v.append(row)
                # refresh as a change test (model of i.i.d. inferences per array)
                p1 = nA / N
                p0 = rec["rf"][fi, ki] / N
                h0 = rec["rh"][ki] / (N * (K - 1))
                for kr in REFRESH_WINDOWS:
                    conf = 1.0 - np.power(1.0 - p0, kr)
                    fals = 1.0 - np.power(1.0 - h0, kr)
                    # first alarm at the fault's age; each alarm refreshes and watches kr inferences at t0;
                    # a failed watch waits for the next alarm at t0. Probabilities 0 give an infinite time.
                    G1 = rmc.geometric(np.clip(p1, 1e-12, 1.0)[:, None], (nE, e12.n_mc)).astype(float)
                    J = rmc.geometric(np.clip(conf, 1e-12, 1.0)[:, None], (nE, e12.n_mc)) - 1
                    # failures before J successes (negative binomial) as a gamma-Poisson mixture; above 1e7 the
                    # Poisson step adds nothing and its mean is kept
                    pp = np.clip(p0, 1e-12, 1.0)[:, None]
                    lam_ = rmc.gamma(np.maximum(J, 1).astype(float), (1.0 - pp) / pp)
                    nb_ = np.where(J > 0, np.where(lam_ < 1e7, rmc.poisson(np.minimum(lam_, 1e7)), lam_), 0.0)
                    T_ = G1 + kr + J * kr + J + nb_
                    never = (p1 == 0)[:, None] | (conf == 0)[:, None] | ((p0 == 0)[:, None] & (J > 0))
                    T_ = np.where(never, np.inf, T_)
                    Jn = np.where(never, np.inf, J + 1.0)
                    rows_r.append({"read": trt, "t_rel": t, "fault": f_, "window": kr,
                                   "confirmed_after_refresh": float(conf.mean()), "false_confirmation": float(fals.mean()),
                                   "found_within_inferences": float((T_ <= N).mean()),
                                   "time_p50": float(np.quantile(T_, 0.5, method="higher")),
                                   "time_p90": float(np.quantile(T_, 0.9, method="higher")),
                                   "refreshes_until_found_p50": float(np.quantile(Jn, 0.5, method="higher")),
                                   "refreshes_per_1000_fault_free": ff["verifications_per_1000_mean"]})
    prim = []
    last = nT - 1
    for pid, g_, f_, ti in (("P1", "weights", "checksum_column_open", last), ("P2", "weights", "checksum_device_stuck", last),
                            ("P3", "readback", "data_column_open", last)):
        sa, sb = keep_s[(g_, f_, "per_time", ti)]
        d = (sa[0] - sb[0], sa[1] - sb[1], sa[2] - sb[2])
        lo, hi = bca_interval(d[1], d[0], [d[2]], e12.level)
        prim.append({"id": pid, "claim": f"share found in {N} inferences, alarm-then-verify minus blind, {f_}, golden {g_}, "
                     f"per_time, t/t0 {t_grid[ti]:g}", "estimate": d[0], "lo": lo, "hi": hi, "p": bca_p(d[1], d[0], [d[2]])})
    sr, sw = keep_s[("readback", "data_column_open", "per_time", last)][0], keep_s[("weights", "data_column_open", "per_time", last)][0]
    d = (sr[0] - sw[0], sr[1] - sw[1], sr[2] - sw[2])
    lo, hi = bca_interval(d[1], d[0], [d[2]], e12.level)
    prim.append({"id": "P4", "claim": f"share found in {N} inferences, alarm-then-verify, data_column_open, golden readback "
                 f"minus weights, per_time, t/t0 {t_grid[last]:g}", "estimate": d[0], "lo": lo, "hi": hi,
                 "p": bca_p(d[1], d[0], [d[2]])})
    adj = holm(np.array([p_["p"] for p_ in prim]))
    for p_, a_ in zip(prim, adj):
        p_["p_holm"] = float(a_)
    for fn, rows in (("tolerance.csv", rows_tau), ("faultfree.csv", rows_ff), ("verify.csv", rows_v),
                     ("refresh.csv", rows_r), ("primary.csv", prim)):
        write_csv(run_dir / fn, rows)
    for r_ in rows_ff:
        log.info("fault-free %s t/t0 %g: group fpr %.4f, verifications per 1000 inferences %.1f (p90 %.1f), alarms "
                 "failing verification %.2e (weights) and %.2e (readback)", r_["read"], r_["t_rel"], r_["group_fpr"],
                 r_["verifications_per_1000_mean"], r_["verifications_per_1000_p90"],
                 r_["alarms_failing_verification_weights"], r_["alarms_failing_verification_readback"])
    for r_ in rows_v:
        if r_["read"] == "per_time":
            log.info("%s %s t/t0 %g: p1 %.4f, verified given alarm %.3f, found in %d: %.3f alarm-then-verify, %.3f blind",
                     r_["golden"], r_["fault"], r_["t_rel"], r_["p1"], r_["verified_given_alarm"], N, r_["found_alarm"],
                     r_["found_blind"])
    for p_ in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p_["id"], p_["claim"], p_["estimate"], p_["lo"],
                 p_["hi"], p_["p"], p_["p_holm"])
    log.info("E12 run %s finished (%.0f s)", runstamp, time.perf_counter() - t_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
