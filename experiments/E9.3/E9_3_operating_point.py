#!/usr/bin/env python3
"""E9.3: at which nominal rate the band, a constant tolerance and the probe-corrected rules should
run when a group is judged by its alarms in a window of inferences.

E9.2 compared the rules at one nominal rate, 1 % per inference and group. For a decision on a window
the nominal rate is a free parameter: a low rate with few alarms required, or a high rate with many.
A constant tolerance changes its actual rate as the residual shrinks or grows with age, so at one
nominal rate it is compared at another operating point than the band. Here every rule runs at six
nominal rates from 3 % to 0.01 % on the arrays of the measured model (E9's builder, one read state per
age), and its window power is taken at the same window false-alarm rate of 1 %, with the count at the
limit randomized so that the rate is met exactly.

Run from the project root:

    python experiments/E9.3/E9_3_operating_point.py            (full run)
    python experiments/E9.3/E9_3_operating_point.py --smoke    (pipeline check)

Outputs per run: results/E9.3/<runstamp>/{config.json, limits.csv, rates.csv, power.csv, best.csv,
primary.csv, records/counts.npz}, logs/E9.3/E9.3_<runstamp>.log.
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
import multiprocessing as mp  # noqa: E402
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
from E9_3_config import FAULTS, RATES, READOUTS, RULES, E93Config  # noqa: E402

EXP = "E9.3"
NAMES = [r[0] for r in RULES]


def cusum(x, k, h, c):
    """Alarms (N x M) of the two-sided CUSUM on the columns of x with limits h (M), joined with
    |x| > c (M); any alarm restarts the column."""
    N, M = x.shape
    sp, sm = np.zeros(M), np.zeros(M)
    al = np.abs(x) > c
    for n in range(N):
        np.maximum(sp + x[n] - k, 0.0, out=sp)
        np.maximum(sm - x[n] - k, 0.0, out=sm)
        a = al[n]
        np.logical_or(a, np.logical_or(sp > h, sm > h), out=a)
        if a.any():
            sp[a] = 0.0
            sm[a] = 0.0
    return al


def array_reads(e, e9, dev, g_min, a, branch, t_grid):
    """One array at every age: row defects and scales of its read state, the residual of the
    constant input at half the age (at t0: of the same read), and the changes by the faults of group 0."""
    m, C, R = e.m, e9.C, e9.R
    lam = e.c / m
    rd, rr, _, rin = streams(e9, branch, m, e.c, a)
    W00 = np.clip(streams(e9, branch, m, e.c, a)[0].normal(0.0, e9.w_sigma, (R, C)), -1.0, 1.0)
    arr = build(e9, dev, g_min, m, e.c, rd, rin, e9.n_mvm)
    rh = np.random.default_rng(np.random.SeedSequence([e.seed_base, branch, a]))
    u00 = float(np.clip(lam * W00[0, :m].sum(), -1.0, 1.0))
    tg = g_min + (1.0 - g_min) * max(u00, 0.0)
    s_ck = 1.0 if tg - g_min < 1.0 - tg else g_min

    def read(t, rng):
        Gp, Gn = dev.drifted(arr["gp"], arr["nup"], t), dev.drifted(arr["gn"], arr["nun"], t)
        ep, en = rng.standard_normal((2,) + Gp.shape)
        gr = float(dev.read(np.array(arr["gr"]), dev.drifted(np.array(arr["gr"]), np.array(arr["nur"]), t), t,
                            rng.standard_normal()))
        return dev.read(arr["gp"], Gp, t, ep), dev.read(arr["gn"], Gn, t, en), gr

    out, g0 = [], None
    for ti, t in enumerate(t_grid):
        P_, N_, gr = read(t, rr)
        g0 = gr if g0 is None else g0
        L = P_ - N_
        D = group_defect(L, m, e.c, C)
        if ti:
            Ph, Nh, gh = read(t / 2.0, rh)
            half, sh = group_defect(Ph - Nh, m, e.c, C).sum(axis=0), g0 / gh
        else:
            half, sh = D.sum(axis=0), 1.0
        dev_ck = np.zeros(R)
        dev_ck[0] = s_ck - P_[0, C]
        fd = np.stack([-L[:, C], dev_ck, lam * (P_[:, 0] if a % 2 == 0 else -N_[:, 0]), lam * L[:, 0]], axis=1)
        out.append({"D": D, "half": half, "now": D.sum(axis=0), "s": g0 / gr, "sh": sh, "fd": fd})
    return arr["X"], out


def statistics(X, S, ri, fault):
    """r, u and uh (N x K, or N x faults for group 0) of one age."""
    s, sh = (S["s"], S["sh"]) if READOUTS[ri] == "ratio" else (1.0, 1.0)
    a = X.mean(axis=1, keepdims=True)
    r = X @ S["D"] if not fault else X @ (S["D"][:, [0]] + S["fd"])
    g = slice(None) if not fault else slice(0, 1)
    return {"r": s * r, "u": s * (r - a * S["now"][None, g]), "uh": s * r - a * (sh * S["half"][None, g])}


def calibrate(e, e9, dev, g_min, t_grid, log):
    """Limits of every rule and rate from the calibration arrays at t0; spread of the difference
    between the probe at an age and at half of it."""
    z = {"r": [], "u": [], "uh": []}
    dP = np.zeros((len(READOUTS), len(t_grid), e.n_cal, e9.C // e.m))
    a2 = []
    for a in range(e.n_cal):
        X, st = array_reads(e, e9, dev, g_min, a, e9.branch_cal, t_grid)
        v = statistics(X, st[0], 0, False)
        a2.append((X.mean(axis=1) ** 2).mean())
        for k_ in z:
            z[k_].append(v[k_])
        for ti, S in enumerate(st):
            dP[0, ti, a], dP[1, ti, a] = S["now"] - S["half"], S["s"] * S["now"] - S["sh"] * S["half"]
    z = {k_: np.concatenate(v, axis=1) for k_, v in z.items()}
    s0 = {k_: math.sqrt((v ** 2).mean()) for k_, v in z.items()}
    lim = np.full((len(RULES), len(RATES), 2), np.inf)          # CUSUM limit or threshold; Shewhart limit of comb
    for ui, (name, sn, kind) in enumerate(RULES):
        x = z[sn] / s0[sn]
        ax = np.abs(x).ravel()
        for pi, p in enumerate(RATES):
            if kind in ("const", "band"):
                lim[ui, pi, 0] = np.quantile(ax, 1.0 - p)
                continue
            c = np.quantile(ax, 1.0 - p / 2.0) if kind == "comb" else np.inf
            M = x.shape[1]

            def rate(h):
                return cusum(x, e.cusum_k, np.full(M, h), np.full(M, c)).mean()

            g = np.geomspace(*e.h_grid)
            lo, hi = 0, len(g) - 1                              # the rate falls with h: bisect on the grid
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if rate(g[mid]) <= p else (mid, hi)
            f = np.linspace(g[lo], g[hi], e.h_fine)
            lo, hi = 0, len(f) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if rate(f[mid]) <= p else (mid, hi)
            lim[ui, pi] = f[hi], c
        log.info("limits of %s: %s", name, " ".join(f"{v:.3f}" for v in lim[ui, :, 0]))
    return lim, s0, np.sqrt((dP ** 2).mean(axis=(2, 3))), float(np.mean(a2))


def worker(arg):
    e, e9, g_min, t_grid, branch, arrays, lim, s0, rho = arg
    dev = MODELS[[v for v in E11_VARIANTS if v[0] == e.variant][0][1]]
    K, nT, nF, w = e9.C // e.m, len(t_grid), len(FAULTS), e.windows[0]
    nw = e9.n_mvm // w
    sh = (len(RULES), len(RATES), len(READOUTS), nT, len(arrays), nw)
    cnt, cf = np.zeros(sh + (K,), np.uint8), np.zeros(sh + (nF,), np.uint8)
    for ai, a in enumerate(arrays):
        X, st = array_reads(e, e9, dev, g_min, a, branch, t_grid)
        cols, h, c, at = [], [], [], []
        for ri in range(len(READOUTS)):
            for ti, S in enumerate(st):
                v, f = statistics(X, S, ri, False), statistics(X, S, ri, True)
                for ui, (name, sn, kind) in enumerate(RULES):
                    x = np.concatenate([v[sn], f[sn]], axis=1) / (s0[sn] * (1.0 if kind == "const" else rho[sn][ri][ti]))
                    for pi in range(len(RATES)):
                        if kind in ("const", "band"):
                            n_ = (np.abs(x) > lim[ui, pi, 0]).reshape(nw, w, K + nF).sum(axis=1)
                            cnt[ui, pi, ri, ti, ai], cf[ui, pi, ri, ti, ai] = n_[:, :K], n_[:, K:]
                        else:
                            cols.append(x)
                            h.append(np.full(K + nF, lim[ui, pi, 0]))
                            c.append(np.full(K + nF, lim[ui, pi, 1]))
                            at.append((ui, pi, ri, ti))
        al = cusum(np.concatenate(cols, axis=1), e.cusum_k, np.concatenate(h), np.concatenate(c))
        al = al.reshape(nw, w, len(at), K + nF).sum(axis=1)
        for i, (ui, pi, ri, ti) in enumerate(at):
            cnt[ui, pi, ri, ti, ai], cf[ui, pi, ri, ti, ai] = al[:, i, :K], al[:, i, K:]
    return arrays[0], cnt, cf


def exact_limit(counts, alpha):
    """k and g so that P(count >= k) + g P(count = k - 1) = alpha over the fault-free windows."""
    h = np.bincount(counts.ravel())
    tail = np.concatenate([np.cumsum(h[::-1])[::-1], [0]]) / h.sum()
    k = int(np.nonzero(tail <= alpha)[0][0])
    return k, float((alpha - tail[k]) / (tail[k - 1] - tail[k])) if k > 0 else 0.0


def soft(counts, k, g):
    """Per array the windows judged faulty, with weight g at k - 1."""
    return ((counts >= k) + g * (counts == k - 1)).reshape(counts.shape[0], -1).sum(axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E9.3")
    args = ap.parse_args()
    e, e9, e11 = E93Config(), E9Config(), E11Config()
    variant = [v for v in E11_VARIANTS if v[0] == e.variant][0]
    dev, g_min = MODELS[variant[1]], variant[2]
    t_grid = list(t_grid_of(dev, e9))
    if args.smoke:
        e = dataclasses.replace(e, n_cal=40, n_eval=40, n_boot=200, branch_eval=e.branch_smoke)
        e9 = dataclasses.replace(e9, law_rows=40_000)
        e11 = dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
        t_grid = [1.0, 1e2, 1e6]
    inputs = [ROOT / "experiments" / n for n in (
        "E9.3/E9_3_operating_point.py", "E9.3/E9_3_config.py", "E9.3/E9_3_protocol.md", "E9.3/independent/e93_check.py",
        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E10/E10_detection_bound.py", "E10/E10_config.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py",
        "E3/E3_config.py", "E1/E1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = {str(p.relative_to(ROOT)): (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None) for p in inputs}
    if None in h0.values() and not args.smoke:
        print("E9.3: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    paths = io_utils.resolve_paths(args.out, exp=EXP, suffix="_smoke" if args.smoke else "")
    run, stamp = paths.run_dir, paths.runstamp
    log = io_utils.get_logger(EXP, paths.logs / f"{EXP}_{stamp}.log")
    log.info("%s run %s starting (smoke=%s, %d rules, %d rates, %d arrays)", EXP, stamp, args.smoke, len(RULES), len(RATES), e.n_eval)
    plan = json.loads(json.dumps({"e9_3": dataclasses.asdict(e), "t_grid": t_grid, "rules": RULES, "rates": RATES,
                                  "readouts": READOUTS, "faults": FAULTS, "smoke": args.smoke}))
    snap = io_utils.config_snapshot(e, vars(args), {"runstamp": stamp, "plan": plan, "pcm_drift_version": pcm_drift.__version__,
                                                    "input_sha256": h0})
    for k_ in ("python", "numpy", "platform"):
        snap.pop(k_, None)
    io_utils.save_json(snap, run / "config.json")
    t0 = time.perf_counter()
    lw = build_laws(0, variant, e9, e11, t_grid)
    base = [np.asarray(lw["base"][(f"band_{ro}", "per_time")], float) for ro in READOUTS]
    lim, s0, dsd, a2 = calibrate(e, e9, dev, g_min, t_grid, log)
    rho = {"r": base, "u": base, "uh": [np.sqrt(b ** 2 + a2 * dsd[ri] ** 2 / s0["uh"] ** 2) for ri, b in enumerate(base)]}
    log.info("calibration done (%.0f s)", time.perf_counter() - t0)
    jobs = [(e, e9, g_min, t_grid, e.branch_eval, list(range(i, min(i + e.chunk, e.n_eval))), lim, s0, rho)
            for i in range(0, e.n_eval, e.chunk)]
    cnt = cf = None
    with mp.get_context("fork").Pool(e.workers) as pool:
        for i0, a_, b_ in pool.imap_unordered(worker, jobs):
            if cnt is None:
                cnt = np.zeros(a_.shape[:4] + (e.n_eval,) + a_.shape[5:], np.uint8)
                cf = np.zeros(b_.shape[:4] + (e.n_eval,) + b_.shape[5:], np.uint8)
            cnt[:, :, :, :, i0:i0 + a_.shape[4]], cf[:, :, :, :, i0:i0 + a_.shape[4]] = a_, b_
    log.info("arrays done (%.0f s)", time.perf_counter() - t0)
    (run / "records").mkdir(exist_ok=True)
    np.savez_compressed(run / "records" / "counts.npz", cnt=cnt, cf=cf, limits=lim, s0=np.array([s0[k_] for k_ in ("r", "u", "uh")]),
                        rho=np.array([rho[k_] for k_ in ("r", "u", "uh")]), dP_sd=dsd, a2=np.array(a2))
    first = worker(jobs[0])
    log.info("R2: the first %d arrays again, counts equal: %s", len(jobs[0][5]),
             np.array_equal(first[1], cnt[:, :, :, :, :len(jobs[0][5])]) and np.array_equal(first[2], cf[:, :, :, :, :len(jobs[0][5])]))
    # tables
    nA, nT = e.n_eval, len(t_grid)
    idx = np.random.default_rng(np.random.SeedSequence([e.seed_base, 91])).integers(0, nA, (e.n_boot, nA))

    def mean_ci(per):
        est, boot = float(per.mean()), per[idx].mean(axis=1)
        jk = (per.sum() - per) / (nA - 1)
        lo, hi = bca_interval(boot, est, [jk], e.level)
        return est, lo, hi, boot, jk

    rows_l = [{"rule": NAMES[u], "rate": RATES[p], "limit": lim[u, p, 0], "shewhart_limit": lim[u, p, 1]}
              for u in range(len(RULES)) for p in range(len(RATES))]
    rows_f, rows_p, keep = [], [], {}
    for wi, n in enumerate(e.windows):
        r_ = n // e.windows[0]
        A = cnt.reshape(cnt.shape[:5] + (-1, r_, cnt.shape[-1])).sum(axis=-2, dtype=np.int64) if r_ > 1 else cnt
        B = cf.reshape(cf.shape[:5] + (-1, r_, cf.shape[-1])).sum(axis=-2, dtype=np.int64) if r_ > 1 else cf
        nwin = A.shape[5]
        for ui, pi, ri in np.ndindex(len(RULES), len(RATES), len(READOUTS)):
            k0, g0 = exact_limit(A[ui, pi, ri, 0], e.alpha_window)
            for ti in range(nT):
                base_ = {"n": n, "rule": NAMES[ui], "rate": RATES[pi], "readout": READOUTS[ri], "t_rel": t_grid[ti]}
                k, g = exact_limit(A[ui, pi, ri, ti], e.alpha_window)
                if wi == 0:
                    f, flo, fhi, *_ = mean_ci(cnt[ui, pi, ri, ti].reshape(nA, -1).sum(axis=1) / (e9.n_mvm * cnt.shape[-1]))
                held = soft(A[ui, pi, ri, ti], k0, g0) / (nwin * A.shape[-1])
                rows_f.append({**base_, "alarm_rate": f if wi == 0 else "", "alarm_rate_lo": flo if wi == 0 else "",
                               "alarm_rate_hi": fhi if wi == 0 else "", "k_t0": k0, "g_t0": g0,
                               "window_rate_held": float(held.mean()), "k": k, "g": g})
                for fi, fn in enumerate(FAULTS):
                    pw = mean_ci(soft(B[ui, pi, ri, ti][..., fi], k, g) / nwin)
                    ph = soft(B[ui, pi, ri, ti][..., fi], k0, g0) / nwin
                    keep[(n, ui, pi, ri, ti, fi)] = pw
                    rows_p.append({**base_, "fault": fn, "power": pw[0], "power_lo": pw[1], "power_hi": pw[2],
                                   "power_held": float(ph.mean())})
    # the rate each rule would be given at t0: the largest mean power over the faults
    best, rows_b = {}, []
    for n in e.windows:
        for ui, ri in np.ndindex(len(RULES), len(READOUTS)):
            score = [np.mean([keep[(n, ui, pi, ri, 0, fi)][0] for fi in range(len(FAULTS))]) for pi in range(len(RATES))]
            pi = best[(n, ui, ri)] = int(np.argmax(score))
            for ti in range(nT):
                for fi, fn in enumerate(FAULTS):
                    v = keep[(n, ui, pi, ri, ti, fi)]
                    rows_b.append({"n": n, "rule": NAMES[ui], "readout": READOUTS[ri], "rate": RATES[pi], "t_rel": t_grid[ti],
                                   "fault": fn, "power": v[0], "power_lo": v[1], "power_hi": v[2]})
    U, Fi, tl, n0 = NAMES.index, FAULTS.index, nT - 1, e.windows[0]
    at = lambda rule, pi, f: keep[(n0, U(rule), pi, 0, tl, Fi(f))]  # noqa: E731
    bst = lambda rule, f: at(rule, best[(n0, U(rule), 0)], f)  # noqa: E731
    end = f"direct, n = {n0}, t/t0 = {t_grid[-1]:g}"
    claims = [
        ("P1", f"band_r - const_r at a rate of 1 %, checksum column open, {end}", at("band_r", RATES.index(1e-2), FAULTS[0]), at("const_r", RATES.index(1e-2), FAULTS[0])),
        ("P2", f"band_r - const_r at a rate of 0.1 %, checksum column open, {end}", at("band_r", RATES.index(1e-3), FAULTS[0]), at("const_r", RATES.index(1e-3), FAULTS[0])),
        ("P3", f"band_r - const_r, each at its best rate of t0, checksum column open, {end}", bst("band_r", FAULTS[0]), bst("const_r", FAULTS[0])),
        ("P4", f"band_u - const_u, each at its best rate of t0, data column open, {end}", bst("band_u", "data_column_open"), bst("const_u", "data_column_open")),
        ("P5", f"comb_u - band_u, each at its best rate of t0, data column open, {end}", bst("comb_u", "data_column_open"), bst("band_u", "data_column_open")),
        ("P6", f"comb_u - band_r, each at its best rate of t0, data column open, {end}", bst("comb_u", "data_column_open"), bst("band_r", "data_column_open"))]
    prim = []
    for pid, what, a, b in claims:
        est, bt, jk = a[0] - b[0], a[3] - b[3], a[4] - b[4]
        lo, hi = bca_interval(bt, est, [jk], e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": bca_p(bt, est, [jk])})
    ps = np.array([p["p"] for p in prim])
    run_ = 0.0
    for r_, i in enumerate(np.argsort(ps, kind="stable")):
        run_ = max(run_, min(1.0, (len(ps) - r_) * ps[i]))
        prim[i]["p_holm"] = float(run_)
    for fn, rows in (("limits.csv", rows_l), ("rates.csv", rows_f), ("power.csv", rows_p), ("best.csv", rows_b), ("primary.csv", prim)):
        with open(run / fn, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    for r in rows_f:
        if r["n"] == n0 and r["rate"] == 1e-2 and r["readout"] == "direct" and r["t_rel"] in (1.0, t_grid[-1]):
            log.info("alarm rate %s at nominal 1 %%, t/t0 %g: %.5f (%.5f to %.5f)", r["rule"], r["t_rel"], r["alarm_rate"],
                     r["alarm_rate_lo"], r["alarm_rate_hi"])
    for p in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p["id"], p["claim"], p["estimate"], p["lo"], p["hi"], p["p"], p["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, stamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
