#!/usr/bin/env python3
"""E12.1: what follows an alarm of the probe-corrected rules, on the arrays of E14.1.

E12 verified every alarm of the band by comparing the 17 columns of the group with the stored
weights, on synthetic arrays, and found that an open data column stays unfound because the band
seldom alarms for it. Here the alarms of the probe-corrected rules start the verification, on the
560 arrays of the trained network and with its activations in order of arrival, for open bit lines,
stuck devices and stuck ADC bits:
  - Trigger: every alarm, or k alarms of the same group within 100 inferences.
  - Verification: the column check of E12 (17 x 128 digital multiplications per group), or both
    probes read once more and compared with their residuals of half the age (two reads of the array,
    all groups at once, no stored weights), or the two together.
Reported per policy: the share of faults found within 8000 inferences and the time to find them,
the verifications and the false confirmations of fault-free arrays, and the added work.
The run also repeats E12's comparison of its alarm counts with E11 on the stored records.

Run from the project root:

    python experiments/E12.1/E12_1_probe_verification.py              (full run)
    python experiments/E12.1/E12_1_probe_verification.py --smoke      (pipeline check)
    python experiments/E12.1/E12_1_probe_verification.py --resume results/E12.1/<runstamp>

Outputs per run: results/E12.1/<runstamp>/{config.json, tolerances.csv, faults.csv, cost.csv,
schedule.csv, primary.csv, records/block_<b>.npz}, logs/E12.1/E12.1_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import NormalDist  # noqa: E402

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
from E11_config import E11Config  # noqa: E402
from E11_false_alarm_control import bca_p  # noqa: E402
from E14_config import E14Config  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_config as cfg141  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E12_1_config import CHECKS, E14_1_RUN, FAULTS, SOURCES, TRIGGERS, E121Config  # noqa: E402

EXP = "E12.1"
RUN141 = ROOT / "results" / "E14.1" / E14_1_RUN
POLICIES = [(s, t, c) for s in SOURCES for t in TRIGGERS for c in CHECKS]


def window_triggers(al, k, n):
    """Triggers (N x M): k (M) alarms within the last n inferences; the count restarts after a trigger."""
    N, M = al.shape
    out = np.zeros((N, M), bool)
    buf = np.zeros((n, M), bool)
    c = np.zeros(M, np.int64)
    for i in range(N):
        s = buf[i % n]
        c -= s
        s[:] = al[i]
        c += s
        hit = out[i]
        np.greater_equal(c, k, out=hit)
        if hit.any():
            buf[:, hit] = False
            c[hit] = 0
    return out


def block_job(bi, prep, rec, k_fix, e, e1, e14, e9, t_grid, r2=False):
    """One block of E14.1: per draw and age the triggers of every group and policy and the
    verifications that fail, fault-free and with every fault."""
    dev = MODELS[e14.model]
    m, lam, g_min = e14.m, e14.c / e14.m, e14.g_min
    Wb = prep[f"W{bi}"].astype(np.float64)
    R, C = Wb.shape
    K = C // m
    ages, i_now, i_half = e141.age_list(t_grid)
    stp = 2.0 ** (e1.adc_bits_data - e1.adc_bits_ck)
    q = float(rec["q"][0])
    U = np.clip(lam * Wb.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
    gold = (1.0 - g_min) * np.concatenate([Wb, U], axis=1)                  # conductance difference of the targets
    tot_gold = float(2.0 * g_min * gold.size + np.abs(gold).sum())
    own_ck = np.concatenate([np.zeros(C, bool), np.ones(K, bool)])

    def outputs(X, S):
        y = X @ (S["Rp"] - S["Rn"])
        return e141.codes(y[:, :C], q, e1.adc_bits_data), e141.codes(y[:, C:], q * stp, e1.adc_bits_ck)

    def comp(S):
        return tot_gold / float((S["Rp"] + S["Rn"]).sum())

    ti_of = [t_grid.index(t) for t in e.t]
    # tolerance of a column, from the further draws of E14.1
    level = 1.0 - e.alpha_v / (m + 1)
    err = {(i, ty): [] for i in range(len(e.t)) for ty in (0, 1)}
    top = max(1000, int(math.ceil(e.alpha_v / (m + 1) * e1.draws_design * prep[f"Xc{bi}"].shape[1] * C)) + 10)
    for d in range(e1.draws_design):
        st = e141.array_state(Wb, dev, e14, e9, np.random.SeedSequence([e1.seed_base, 2, bi, d]), ages)[1]
        X = prep[f"Xc{bi}"][d % e1.draws] / 255.0
        G = X @ gold
        for i, ti in enumerate(ti_of):
            cd, ck = outputs(X, st[i_now[ti]])
            a = comp(st[i_now[ti]])
            for ty, v in ((0, a * q * cd - G[:, :C]), (1, a * q * stp * ck - G[:, C:])):
                v = np.abs(v).ravel()
                err[(i, ty)].append(np.partition(v, v.size - top)[v.size - top:] if v.size > top else v)
        n_col = (X.shape[0] * e1.draws_design * C, X.shape[0] * e1.draws_design * K)
    tol = np.zeros((len(e.t), 2))
    for (i, ty), v in err.items():
        v = np.sort(np.concatenate(v))
        drop = n_col[ty] - 1 - int(math.ceil(level * (n_col[ty] - 1)))       # values above the quantile ('higher')
        tol[i, ty] = v[v.size - 1 - drop]

    nT, nS, nF, D = len(e.t), len(SOURCES), len(FAULTS), e1.draws
    N = prep[f"Xe{bi}"].shape[1]
    rules = [cfg141.RULES[[r[0] for r in cfg141.RULES].index(s)] for s in SOURCES]
    ui = [[r[0] for r in cfg141.RULES].index(s) for s in SOURCES]
    f14 = [cfg141.FAULTS.index(f) for f in FAULTS]
    zv = -NormalDist().inv_cdf(e.alpha_v / 2.0 / 2.0)                        # either of two probes, two-sided
    out = {"tol": tol, "trig": np.zeros((nS, 2, nT, D, K), np.int32), "false_columns": np.zeros((nS, 2, nT, D, K), np.int32),
           "any": np.zeros((nS, 2, nT, D), np.int32), "false_probe": np.zeros((nT, D, K), bool),
           "found": np.full((nS, 2, 2, nF, nT, D), N, np.int32), "first": np.full((nS, 2, nF, nT, D), N, np.int32),
           "n_trig": np.zeros((nS, 2, nF, nT, D), np.int32), "probe_fails": np.zeros((nF, nT, D), bool),
           "column_fails": np.zeros((nF, nT, D)), "column_fails_ok": np.zeros((nT, D)), "equal": np.array(True)}
    for d in range(D if not r2 else 1):
        arr, st = e141.array_state(Wb, dev, e14, e9, np.random.SeedSequence([e1.seed_base, 1, bi, d]), ages)
        fp = e141.fault_plan(bi, d, R, K, m, e1)
        g = fp["g"]
        X = prep[f"Xe{bi}"][d] / 255.0
        a_m = X.sum(axis=1) / rec["p_m"].sum()
        G = X @ gold
        for i, ti in enumerate(ti_of):
            S = st[i_now[ti]]
            cd, ck = outputs(X, S)
            a = comp(S)
            lim_c = np.where(own_ck, tol[i, 1], tol[i, 0])
            y = np.concatenate([a * q * cd, a * q * stp * ck], axis=1)
            bad = np.abs(y - G) > lim_c
            fail = bad[:, :C].reshape(N, K, m).any(axis=2) | bad[:, C:]
            r = e141.residual(cd, ck, q, m, lam, stp)
            cg, kg = cd[:, g * m:(g + 1) * m], ck[:, g]
            Gg, others = G[:, g * m:(g + 1) * m], bad[:, g * m:(g + 1) * m]
            rf, ff = np.empty((N, nF)), np.empty((N, nF), bool)
            for fi, name in enumerate(FAULTS):
                D_, k_, b_, bk = cg, kg, others, bad[:, C + g]
                if name.startswith("adc_"):
                    b, v = map(int, name.split("_")[1:])
                    new = {fp["j1"]: e141.stuck_code(cg[:, fp["j1"]], b, v)}
                else:
                    new = {j: e141.codes(X @ rd_, q * (stp if j == m else 1.0), e1.adc_bits_ck if j == m else e1.adc_bits_data)
                           for j, (rd_, _, _) in e141.faulty_columns(name, S, arr["gt_p"], fp, C, m, g_min).items()}
                for j, c_ in new.items():
                    if j == m:
                        k_, bk = c_, np.abs(a * q * stp * c_ - G[:, C + g]) > tol[i, 1]
                    else:
                        D_, b_ = D_.copy() if D_ is cg else D_, b_.copy() if b_ is others else b_
                        D_[:, j], b_[:, j] = c_, np.abs(a * q * c_ - Gg[:, j]) > tol[i, 0]
                rf[:, fi] = k_ * (q * stp) - lam * q * D_.sum(axis=1)
                ff[:, fi] = b_.any(axis=1) | bk
            allr, own = np.concatenate([r, rf], axis=1), np.concatenate([np.arange(K), np.full(nF, g)])
            fails = np.concatenate([fail, ff], axis=1)
            out["column_fails"][:, i, d], out["column_fails_ok"][i, d] = ff.mean(axis=0), fail.mean()
            # probes read again: the same read state, compared with half the age
            lim = zv * rec["dP_sd"][0, :, 0, 0, ti]
            P, h = rec["P"][0, :, 0, 0, ti, d], rec["P"][1, :, 0, 0, ti, d]
            pf = np.abs(rec["Pf"][f14, :, 0, 0, ti, d] - h[None, :, g]) > lim[None]
            out["probe_fails"][:, i, d] = pf.any(axis=1)
            out["false_probe"][i, d] = (np.abs(P - h) > lim[:, None]).any(axis=0)
            als = []
            for si, (name, sn, kind) in enumerate(rules):
                z = allr
                if sn != "r":
                    use = rec["P"][1 if sn == "pm_half" else 0, cfg141.PROBES.index("mean"), 0, 0, ti, d]
                    z = allr - a_m[:, None] * use[own][None]
                s0 = rec["s0"][cfg141.STATS.index(sn), 0, 0, d]
                th, c_ = rec["theta0"][ui[si], :, 0, 0, d]
                f_t = prep["law_base_direct"][ti] if kind == "band" else rec["rho"][cfg141.STATS.index(sn), 0, 0, ti]
                x = z / (s0 * f_t)
                al = np.abs(x) > th if kind in ("band", "bandw") else e141.cusum_alarms(
                    x, e1.cusum_k, np.full(x.shape[1], th), np.full(x.shape[1], c_))
                w = al.reshape(-1, e.window, al.shape[1]).sum(axis=1)
                out["equal"] &= np.array_equal(w[:, :K], rec["ev_w"][ui[si], 0, 0, ti, d]) and \
                    np.array_equal(w[:, K:].T, rec["ft_w"][f14, ui[si], 0, 0, ti, d])
                als.append(al)
            big = np.concatenate(als, axis=1)
            win = window_triggers(big, np.repeat(k_fix, K + nF), e.window)
            for tr, T_ in enumerate((big, win)):
                T_ = T_.reshape(N, nS, K + nF)
                out["trig"][:, tr, i, d] = T_[:, :, :K].sum(axis=0)
                out["any"][:, tr, i, d] = T_[:, :, :K].any(axis=2).sum(axis=0)
                out["false_columns"][:, tr, i, d] = (T_[:, :, :K] & fails[:, None, :K]).sum(axis=0)
                F_ = T_[:, :, K:]
                hit = F_ & fails[:, None, K:]
                first = np.where(F_.any(axis=0), F_.argmax(axis=0), N)
                out["first"][:, tr, :, i, d], out["n_trig"][:, tr, :, i, d] = first, F_.sum(axis=0)
                out["found"][:, tr, 0, :, i, d] = np.where(hit.any(axis=0), hit.argmax(axis=0), N)
                out["found"][:, tr, 1, :, i, d] = np.where(out["probe_fails"][None, :, i, d], first, N)
    return out


def worker(arg):
    bi, k_fix, e, e1, e14, t_grid, run_dir, prep_path = arg
    part = Path(run_dir) / "partial" / f"block_{bi}.done"
    if part.exists():
        return bi, 0.0
    t0 = time.perf_counter()
    prep = np.load(prep_path)
    with np.load(RUN141 / "records" / f"block_{bi}.npz") as Z:
        rec = {k_: Z[k_] for k_ in ("q", "p_m", "P", "Pf", "dP_sd", "s0", "theta0", "rho", "ev_w", "ft_w")}
    out = block_job(bi, prep, rec, k_fix, e, e1, e14, E9Config(), t_grid)
    np.savez_compressed(Path(run_dir) / "records" / f"block_{bi}.npz", **out)
    part.write_text("done\n", encoding="utf-8")
    return bi, time.perf_counter() - t0


def compare_e12(log):
    """E12's alarm counts against E11's records: the counts of the fault-free groups, and the counts of
    group 0 under a fault divided by 2000 (E11 stores the share)."""
    a, b = ROOT / "results/E12/20261221_0203/records/arrays.npz", ROOT / "results/E11/20261220_1107/records/hermes1.npz"
    if not (a.exists() and b.exists()):
        log.info("R0b: records of E12 or E11 not present, comparison left out")
        return
    A, B = np.load(a), np.load(b)
    from E12_config import FAULTS as F12, READS as R12
    n, bad = 0, 0
    for ki, trt in enumerate(R12):
        pairs = [(A["cnt0"][ki], B[f"{trt}__band_direct__cnt"])] + \
            [(A["nA"][fi, ki] / 2000.0, B[f"{trt}__band_direct__det_{f_}"]) for fi, f_ in enumerate(F12)]
        for mine, ref in pairs:
            n, bad = n + ref.size, bad + int((mine != ref).sum())
    log.info("R0b: E12's alarm counts equal E11's records: %s (%d values, %d differ)", bad == 0, n, bad)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E12.1")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = E121Config()
    p141 = json.loads((RUN141 / "config.json").read_text(encoding="utf-8"))["plan"]
    tup = lambda v: tuple(map(tup, v)) if isinstance(v, list) else v  # noqa: E731
    e1 = cfg141.E141Config(**{k_: tup(v) for k_, v in p141["e14_1"].items()})
    e14 = E14Config(**{k_: tup(v) for k_, v in p141["e14"].items()})
    t_grid = p141["t_grid"]
    inputs = [ROOT / "experiments" / n for n in (
        "E12.1/E12_1_probe_verification.py", "E12.1/E12_1_config.py", "E12.1/E12_1_protocol.md",
        "E12.1/independent/e121_check.py", "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py", "E14/E14_workload.py",
        "E14/E14_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_measured_statistics.py",
        "E9/E9_config.py")] + [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")] + \
        [RUN141 / "config.json"]
    h0 = net14.file_hashes(inputs)
    if None in h0.values() and not args.smoke:
        print("E12.1: inputs missing: " + ", ".join(k_ for k_, v in h0.items() if v is None), file=sys.stderr)
        return 1
    nb = sum(1 for _ in (RUN141 / "records").glob("block_*.npz"))
    todo = list(range(nb)) if not args.smoke else [0, nb - 1]
    if args.smoke:
        e = dataclasses.replace(e, t=(1.0, 1e4), n_boot=200)
    plan = json.loads(json.dumps({"e12_1": dataclasses.asdict(e), "e14_1_run": E14_1_RUN, "sources": SOURCES, "triggers": TRIGGERS,
                                  "checks": CHECKS, "faults": FAULTS, "blocks": todo, "smoke": args.smoke}))
    if args.resume:
        run_dir = Path(args.resume).resolve()
        stamp = run_dir.name
        log = io_utils.get_logger(EXP, ROOT / "logs" / EXP / f"{EXP}_{stamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            log.info("%s run %s: resume refused; plan or inputs differ from config.json", EXP, stamp)
            return 1
        log.info("%s run %s resumed", EXP, stamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp=EXP, suffix="_smoke" if args.smoke else "")
        run_dir, stamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger(EXP, paths.logs / f"{EXP}_{stamp}.log")
        log.info("%s run %s starting (smoke=%s, %d policies, %d faults, %d blocks of E14.1 run %s)", EXP, stamp, args.smoke,
                 len(POLICIES), len(FAULTS), len(todo), E14_1_RUN)
        snap = io_utils.config_snapshot(e, vars(args), {"runstamp": stamp, "plan": plan, "pcm_drift_version": pcm_drift.__version__,
                                                        "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    compare_e12(log)
    prep_path = RUN141 / "partial" / "prep.npz"
    if not prep_path.exists():
        prep_path = run_dir / "partial" / "prep.npz"
        if not prep_path.exists():
            np.savez(prep_path, **e141.prepare(e1, e14, E9Config(), E11Config(), t_grid, False)[0])
        log.info("inputs of E14.1 computed again")
    # k of the window trigger: E14.1's calibration runs at t0, all arrays
    names = [r[0] for r in cfg141.RULES]
    hist = np.zeros((len(SOURCES), e.window + 1), np.int64)
    for b in range(nb):
        with np.load(RUN141 / "records" / f"block_{b}.npz") as Z:
            c_ = Z["cal_w"][[names.index(s) for s in SOURCES], 0, 0]
        for si in range(len(SOURCES)):
            hist[si] += np.bincount(c_[si].ravel(), minlength=e.window + 1)
    k_fix = e141.smallest_k(hist, e.alpha_window)
    log.info("k of the window trigger: %s", ", ".join(f"{s} {k}" for s, k in zip(SOURCES, k_fix)))
    with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
        for i, (b, sec) in enumerate(pool.imap_unordered(worker, [(b, k_fix, e, e1, e14, t_grid, str(run_dir), str(prep_path)) for b in todo])):
            if i % 10 == 0 or i == len(todo) - 1:
                log.info("block %d done (%.0f s; %d of %d, %.0f s since the start)", b, sec, i + 1, len(todo), time.perf_counter() - t0)
    out = tables(run_dir, e, e1, e14, todo, prep_path)
    log.info("R0a: alarms per window of every source equal E14.1's records: %s", out["equal"])
    prep = np.load(prep_path)
    with np.load(RUN141 / "records" / f"block_{todo[0]}.npz") as Z:
        rec = {k_: Z[k_] for k_ in ("q", "p_m", "P", "Pf", "dP_sd", "s0", "theta0", "rho", "ev_w", "ft_w")}
    again, old = block_job(todo[0], prep, rec, k_fix, e, e1, e14, E9Config(), t_grid, r2=True), np.load(run_dir / "records" / f"block_{todo[0]}.npz")
    log.info("R2: draw 0 of block %d computed again, equal: %s", todo[0],
             all(np.array_equal(again[k_][..., 0], old[k_][..., 0]) for k_ in ("found", "first", "n_trig", "column_fails", "any")))
    for p in out["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p["id"], p["claim"], p["estimate"], p["lo"], p["hi"], p["p"], p["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, stamp, time.perf_counter() - t0)
    return 0


def tables(run_dir, e, e1, e14, todo, prep_path):
    Z = [dict(np.load(run_dir / "records" / f"block_{b}.npz")) for b in todo]
    with np.load(prep_path) as P:
        N = P[f"Xe{todo[0]}"].shape[1]
        cols = [P[f"W{b}"].shape[1] for b in todo]
    nb = len(todo)
    idx = np.random.default_rng(np.random.SeedSequence([e.seed_base, 11])).integers(0, nb, (e.n_boot, nb))
    ci = lambda num, den: net14.ratio_ci(np.asarray(num, float), np.asarray(den, float), idx, e)  # noqa: E731
    names = [r[0] for r in cfg141.RULES]
    rows_t = [{"block": b, "cols": cols[i], "t_rel": t, "tolerance_data": z["tol"][ti, 0], "tolerance_checksum": z["tol"][ti, 1],
               "adc_step": float(np.load(RUN141 / "records" / f"block_{b}.npz")["q"][0])}
              for i, (b, z) in enumerate(zip(todo, Z)) for ti, t in enumerate(e.t)]
    keep, rows_f = {}, []
    dr = [e1.draws] * nb
    for si, tr, ch, fi, ti in np.ndindex(len(SOURCES), 2, len(CHECKS), len(FAULTS), len(e.t)):
        v = np.stack([z["found"][si, tr, ch, fi, ti] if ch < 2 else z["found"][si, tr, :, fi, ti].min(axis=0) for z in Z])
        est, lo, hi, _, _, bt, jk = ci((v < N).sum(axis=1), dr)
        keep[(si, tr, ch, fi, ti)] = (est, bt, jk)
        got = v[v < N]
        s_ = np.sort(np.where(v < N, v + 1.0, np.inf).ravel())
        med = float(s_[(s_.size - 1) // 2])
        rows_f.append({"source": SOURCES[si], "trigger": TRIGGERS[tr], "check": CHECKS[ch], "fault": FAULTS[fi], "t_rel": e.t[ti],
                       "found": est, "found_lo": lo, "found_hi": hi, "median_time": med,
                       "median_time_found": float(np.median(got) + 1) if got.size else "",
                       "found_1000": float((v < 1000).mean()),
                       "triggers": float(np.mean([z["n_trig"][si, tr, fi, ti].mean() for z in Z])),
                       "columns_fail": float(np.mean([z["column_fails"][fi, ti].mean() for z in Z])),
                       "probe_fails": float(np.mean([z["probe_fails"][fi, ti].mean() for z in Z]))})
    rows_c = []
    macs = np.array([(e14.m + 1) / c_ for c_ in cols])                 # column check of one group / one inference of the tile
    for si, tr, ch, ti in np.ndindex(len(SOURCES), 2, len(CHECKS), len(e.t)):
        tg = np.array([z["trig"][si, tr, ti].sum() for z in Z], float)
        an = np.array([z["any"][si, tr, ti].sum() for z in Z], float)
        n_inf = np.full(nb, float(N * e1.draws))
        by_probe = np.array([(z["trig"][si, tr, ti] * z["false_probe"][ti]).sum() for z in Z], float)
        by_columns = np.array([(z["false_columns"][si, tr, ti] * (~z["false_probe"][ti] if ch == 2 else 1)).sum() for z in Z], float)
        fa = by_columns * (ch != 1) + by_probe * (ch != 0)
        work = tg * macs * (ch != 1) + 2.0 * an * (ch != 0)
        a, b_, c_ = ci(tg, n_inf), ci(fa, n_inf), ci(work, n_inf)
        keep[("trig", si, tr, ti)] = (a[0] * 1000.0, a[5] * 1000.0, a[6] * 1000.0)
        rows_c.append({"source": SOURCES[si], "trigger": TRIGGERS[tr], "check": CHECKS[ch], "t_rel": e.t[ti],
                       "triggers_per_1000": a[0] * 1000.0, "triggers_lo": a[1] * 1000.0, "triggers_hi": a[2] * 1000.0,
                       "false_confirmations_per_1e6": b_[0] * 1e6, "false_lo": b_[1] * 1e6, "false_hi": b_[2] * 1e6,
                       "added_work": c_[0], "added_work_lo": c_[1], "added_work_hi": c_[2],
                       "columns_fail_fault_free": float(np.mean([z["column_fails_ok"][ti].mean() for z in Z])),
                       "probe_fails_fault_free": float(np.mean([z["false_probe"][ti].mean() for z in Z]))})
    # probes on a schedule: found at the first read after the fault, or not at all with this read state
    rows_s = []
    for fi, ti in np.ndindex(len(FAULTS), len(e.t)):
        est, lo, hi, *_ = ci([z["probe_fails"][fi, ti].sum() for z in Z], dr)
        for T_ in (100, 1000, 10000):
            rows_s.append({"fault": FAULTS[fi], "t_rel": e.t[ti], "period": T_, "added_work": 2.0 / T_, "found": est, "found_lo": lo,
                           "found_hi": hi, "median_time": T_ / 2.0})
    tp = e.t.index(e.t_primary)
    S, F = SOURCES.index, FAULTS.index
    old = (S("band"), 0, 0)
    at = f"t/t0 = {e.t_primary:g}"
    cl = [("P1", f"found within {N} inferences, data line open: comb_pm, window, probe - band, alarm, columns, {at}", keep[(S("comb_pm"), 1, 1, F("data_line_open"), tp)], keep[old + (F("data_line_open"), tp)]),
          ("P2", f"found within {N} inferences, adc_6_1: comb_pm, window, columns - band, alarm, columns, {at}", keep[(S("comb_pm"), 1, 0, F("adc_6_1"), tp)], keep[old + (F("adc_6_1"), tp)]),
          ("P3", f"found within {N} inferences, adc_5_1: comb_pm - band, both window, columns, {at}", keep[(S("comb_pm"), 1, 0, F("adc_5_1"), tp)], keep[(S("band"), 1, 0, F("adc_5_1"), tp)]),
          ("P4", f"found within {N} inferences, data line open: probe - columns, both after comb_pm, window, {at}", keep[(S("comb_pm"), 1, 1, F("data_line_open"), tp)], keep[(S("comb_pm"), 1, 0, F("data_line_open"), tp)]),
          ("P5", f"verifications per 1000 inferences of a fault-free array: comb_pm, window - band, alarm, {at}", keep[("trig", S("comb_pm"), 1, tp)], keep[("trig", S("band"), 0, tp)])]
    prim = []
    for pid, what, a, b in cl:
        est, bt, jk = a[0] - b[0], a[1] - b[1], a[2] - b[2]
        lo, hi = bca_interval(bt, est, [jk], e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": bca_p(bt, est, [jk])})
    for p, h in zip(prim, net14.holm(np.array([p["p"] for p in prim]))):
        p["p_holm"] = float(h)
    for fn, rows in (("tolerances.csv", rows_t), ("faults.csv", rows_f), ("cost.csv", rows_c), ("schedule.csv", rows_s), ("primary.csv", prim)):
        net14.write_csv(run_dir / fn, rows)
    return {"equal": all(bool(z["equal"]) for z in Z), "primary": prim}


if __name__ == "__main__":
    sys.exit(main())
