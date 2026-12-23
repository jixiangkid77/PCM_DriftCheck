#!/usr/bin/env python3
"""E13.1: the probe-corrected rules under device deviations that a row, a column or the array share.

E13 kept the band inside its false-alarm budget by adding the covariance of the shared deviations to
the law, which needs the shared fraction f. Here f is not known. The arrays are E13's (measured model,
every structure, quantity and fraction), each array sets its limits at t0 on its own inferences, and
the scale over the age is either E11's law for independent deviations or measured: at every age the
root mean square of the probe-corrected residual on 256 test inputs. Reported are the false-alarm rate
of the band on the residual and of the rules on the probe-corrected residual, and the window power for
an open data bit line and an open checksum column.

Run from the project root:

    python experiments/E13.1/E13_1_probe_correlated.py            (full run)
    python experiments/E13.1/E13_1_probe_correlated.py --smoke    (pipeline check)
    python experiments/E13.1/E13_1_probe_correlated.py --resume results/E13.1/<runstamp>

Outputs per run: results/E13.1/<runstamp>/{config.json, fpr.csv, power.csv, limits.csv, primary.csv,
records/<configuration>.npz}, logs/E13.1/E13.1_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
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
from E9_measured_statistics import group_defect, t_grid_of  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import bca_p, build_laws  # noqa: E402
from E13_config import E13Config  # noqa: E402
from E13_correlated_deviations import build_meas  # noqa: E402
from E14_workload import file_hashes, holm, ratio_ci, write_csv  # noqa: E402
from E14_1_probe_rules import cusum_alarms, cusum_limit, smallest_k, upper_quantile  # noqa: E402
from E13_1_config import FAULTS, QUANTITIES, READOUTS, RULES, STRUCTURES, E131Config  # noqa: E402

EXP = "E13.1"


def configurations(e):
    return [("none", "none", 0.0)] + [(s, q, f) for s in STRUCTURES for q in QUANTITIES for f in e.f_grid]


def tag_of(c):
    return "baseline" if c[2] == 0.0 else f"{c[0]}__{c[1]}__f{c[2]:g}"


def run_configuration(conf, e, e9, dev, g_min, t_grid, base, arrays):
    e13 = E13Config()
    m, lam, C, R, K = e.m, e.c / e.m, e9.C, e9.R, e9.C // e.m
    nT, nU, nF, nO, w = len(t_grid), len(RULES), len(FAULTS), len(READOUTS), e.window
    nw = e9.n_mvm // w
    n = len(arrays)
    out = {"cal_w": np.zeros((nU, n, e.n_cal_inf // w, K), np.uint8), "ev_w": np.zeros((nU, nO, nT, n, nw, K), np.uint8),
           "ft_w": np.zeros((nF, nU, nO, nT, n, nw), np.uint8), "lim": np.zeros((nU, 2, n)), "s0": np.zeros((2, n)),
           "scale": np.zeros((nO, nT, n)), "sum2_r": np.zeros((nO, nT, n, K))}
    for ai, a in enumerate(arrays):
        arr, rr, _ = build_meas(("hermes1",) + conf, a, False, e9, e13, dev, g_min, e9.n_mvm)
        rx, rt = [np.random.default_rng(s) for s in np.random.SeedSequence([e.seed_base, a]).spawn(2)]
        X, Xc, Xt = arr["X"], rx.random((e.n_cal_inf, R)), rt.random((e.n_test, R))
        ax, ac, at = X.mean(axis=1)[:, None], Xc.mean(axis=1)[:, None], Xt.mean(axis=1)[:, None]
        cols, hs, cs, where, g0, rms0 = [], [], [], [], None, None
        for ti, t in enumerate(t_grid):
            Gp, Gn = dev.drifted(arr["gp"], arr["nup"], t), dev.drifted(arr["gn"], arr["nun"], t)
            ep, en = rr.standard_normal((2,) + Gp.shape)                        # E9's order: read state, then reference
            P_, N_ = dev.read(arr["gp"], Gp, t, ep), dev.read(arr["gn"], Gn, t, en)
            gr = float(dev.read(np.array(arr["gr"]), dev.drifted(np.array(arr["gr"]), np.array(arr["nur"]), t), t, rr.standard_normal()))
            g0 = gr if g0 is None else g0
            L = P_ - N_
            D = group_defect(L, m, e.c, C)
            F = np.stack([lam * (P_[:, 0] if a % 2 == 0 else -N_[:, 0]), -L[:, C]], axis=1)
            r, P = X @ D, D.sum(axis=0)
            rf = r[:, [0]] + X @ F
            stat = {"r": np.concatenate([r, rf], axis=1),
                    "u": np.concatenate([r - ax * P[None], rf - ax * P[0]], axis=1)}
            rms = float(np.sqrt(((Xt @ D - at * P[None]) ** 2).mean()))
            if ti == 0:
                rms0 = rms
                rc = Xc @ D
                z0 = {"r": rc, "u": rc - ac * P[None]}
                for i, sn in enumerate(("r", "u")):
                    out["s0"][i, ai] = np.sqrt((z0[sn] ** 2).mean())
                for ui, (name, sn, kind, sc) in enumerate(RULES):
                    x = z0[sn] / out["s0"][("r", "u").index(sn), ai]
                    if kind == "band":
                        th, c_ = upper_quantile(x, 1.0 - e.fpr0), np.inf
                        al = np.abs(x) > th
                    else:
                        c_ = upper_quantile(x, 1.0 - e.fpr0 / 2.0)
                        th = cusum_limit(x, e.cusum_k, e.fpr0, e, c_)
                        al = cusum_alarms(x, e.cusum_k, np.full(K, th), np.full(K, c_))
                    out["lim"][ui, :, ai] = th, c_
                    out["cal_w"][ui, ai] = al.reshape(-1, w, K).sum(axis=1)
            for ri, ro in enumerate(READOUTS):
                s = g0 / gr if ro == "ratio" else 1.0
                out["scale"][ri, ti, ai] = s * rms / rms0
                out["sum2_r"][ri, ti, ai] = ((s * r) ** 2).sum(axis=0)
                for ui, (name, sn, kind, sc) in enumerate(RULES):
                    f_t = base[ri][ti] if sc == "law" else out["scale"][ri, ti, ai]
                    x = s * stat[sn] / (out["s0"][("r", "u").index(sn), ai] * f_t)
                    if kind == "band":
                        c_ = (np.abs(x) > out["lim"][ui, 0, ai]).reshape(nw, w, K + nF).sum(axis=1)
                        out["ev_w"][ui, ri, ti, ai], out["ft_w"][:, ui, ri, ti, ai] = c_[:, :K], c_[:, K:].T
                    else:
                        cols.append(x)
                        hs.append(np.full(K + nF, out["lim"][ui, 0, ai]))
                        cs.append(np.full(K + nF, out["lim"][ui, 1, ai]))
                        where.append((ui, ri, ti))
        al = cusum_alarms(np.concatenate(cols, axis=1), e.cusum_k, np.concatenate(hs), np.concatenate(cs))
        al = al.reshape(nw, w, len(where), K + nF).sum(axis=1)
        for i, (ui, ri, ti) in enumerate(where):
            out["ev_w"][ui, ri, ti, ai], out["ft_w"][:, ui, ri, ti, ai] = al[:, i, :K], al[:, i, K:].T
    return out


def worker(arg):
    conf, e, e9, g_min, t_grid, base, run_dir = arg
    tag = tag_of(conf)
    part = Path(run_dir) / "partial" / f"{tag}.done"
    if part.exists():
        return tag, 0.0
    t0 = time.perf_counter()
    dev = MODELS[[v for v in E11_VARIANTS if v[0] == e.variant][0][1]]
    np.savez_compressed(Path(run_dir) / "records" / f"{tag}.npz",
                        **run_configuration(conf, e, e9, dev, g_min, t_grid, base, list(range(e.n_eval))))
    part.write_text("done\n", encoding="utf-8")
    return tag, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E13.1")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e9, e11 = E131Config(), E9Config(), E11Config()
    variant = [v for v in E11_VARIANTS if v[0] == e.variant][0]
    dev, g_min = MODELS[variant[1]], variant[2]
    t_grid = list(t_grid_of(dev, e9))
    if args.smoke:
        e = dataclasses.replace(e, n_eval=12, f_grid=(0.3,), n_boot=200)
    inputs = [ROOT / "experiments" / n for n in (
        "E13.1/E13_1_probe_correlated.py", "E13.1/E13_1_config.py", "E13.1/E13_1_protocol.md", "E13.1/independent/e131_check.py",
        "E13/E13_correlated_deviations.py", "E13/E13_config.py", "E14.1/E14_1_probe_rules.py", "E14/E14_workload.py",
        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E10/E10_detection_bound.py", "E10/E10_config.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = file_hashes(inputs)
    if None in h0.values() and not args.smoke:
        print("E13.1: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    confs = configurations(e)
    plan = json.loads(json.dumps({"e13_1": dataclasses.asdict(e), "t_grid": t_grid, "rules": RULES, "faults": FAULTS,
                                  "readouts": READOUTS, "configurations": confs, "smoke": args.smoke}))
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
        log.info("%s run %s starting (smoke=%s, %d configurations, %d rules, %d arrays)", EXP, stamp, args.smoke, len(confs),
                 len(RULES), e.n_eval)
        snap = io_utils.config_snapshot(e, vars(args), {"runstamp": stamp, "plan": plan, "pcm_drift_version": pcm_drift.__version__,
                                                        "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    lw = build_laws(0, variant, e9, e11, t_grid)
    base = [np.asarray(lw["base"][(f"band_{ro}", "per_time")], float) for ro in READOUTS]
    with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
        for tag, sec in pool.imap_unordered(worker, [(c, e, e9, g_min, t_grid, base, str(run_dir)) for c in confs]):
            log.info("%s done (%.0f s; %.0f s since the start)", tag, sec, time.perf_counter() - t0)
    # R0: the residuals are those of E13 (sum of squares per array, age and group), where its records are present
    n, bad = 0, 0
    for c in confs:
        p = ROOT / "results" / "E13" / e.r0_e13_run / "records" / (f"hermes1__{tag_of(c)}.npz")
        if not p.exists():
            continue
        A, B = np.load(run_dir / "records" / f"{tag_of(c)}.npz")["sum2_r"].sum(axis=3), np.load(p)
        for ri, ro in enumerate(READOUTS):
            ref = B[f"sum_z2__{ro}"][:e.n_eval]
            n, bad = n + ref.size, bad + int((np.abs(A[ri].T - ref) > 1e-9 * np.abs(ref)).sum())
    log.info("R0: sums of squares of the residuals equal E13's records: %s (%d values, %d differ)", bad == 0 and n > 0, n, bad)
    again = run_configuration(confs[-1], e, e9, dev, g_min, t_grid, base, [0, 1, 2])
    old = np.load(run_dir / "records" / f"{tag_of(confs[-1])}.npz")
    log.info("R2: three arrays of %s again, counts equal: %s", tag_of(confs[-1]),
             np.array_equal(again["ev_w"], old["ev_w"][:, :, :, :3]) and np.array_equal(again["ft_w"], old["ft_w"][:, :, :, :, :3]))
    out = tables(run_dir, e, e9, t_grid, confs)
    for r in out["worst"]:
        log.info("largest false-alarm rate over the ages after t0, %s, %s, f = %g: %s", r["structure"], r["quantity"], r["f"],
                 ", ".join(f"{n_} {100 * r[n_]:.2f} %" for n_ in [q[0] for q in RULES]))
    for p in out["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p["id"], p["claim"], p["estimate"], p["lo"], p["hi"], p["p"], p["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, stamp, time.perf_counter() - t0)
    return 0


def tables(run_dir, e, e9, t_grid, confs):
    names = [r[0] for r in RULES]
    K, n = e9.C // e.m, e.n_eval
    idx = np.random.default_rng(np.random.SeedSequence([e.seed_base, 91])).integers(0, n, (e.n_boot, n))
    ci = lambda num, den: ratio_ci(np.asarray(num, float), np.full(n, float(den)), idx, e)  # noqa: E731
    rows_f, rows_p, rows_l, worst, keep = [], [], [], [], {}
    for c in confs:
        Z = np.load(run_dir / "records" / f"{tag_of(c)}.npz")
        ev, ft, lim, s0, sc = Z["ev_w"], Z["ft_w"], Z["lim"], Z["s0"], Z["scale"]
        b = {"structure": c[0], "quantity": c[1], "f": c[2]}
        big = {}
        for ui, name in enumerate(names):
            rows_l.append({**b, "rule": name, "s0_median": float(np.median(s0[("r", "u").index(RULES[ui][1])])),
                           "limit_median": float(np.median(lim[ui, 0]))})
            for ri, ti in np.ndindex(len(READOUTS), len(t_grid)):
                cnt = ev[ui, ri, ti].sum(axis=(1, 2), dtype=np.int64)
                est, lo, hi, _, _, bt, jk = ci(cnt, e9.n_mvm * K)
                keep[("fpr", c, name, ri, ti)] = (est, bt, jk)
                per = cnt / (e9.n_mvm * K)
                rows_f.append({**b, "rule": name, "readout": READOUTS[ri], "t_rel": t_grid[ti], "fpr": est, "fpr_lo": lo, "fpr_hi": hi,
                               "array_p90": float(np.quantile(per, 0.9)), "array_max": float(per.max()),
                               "arrays_above_budget": float((per > e.fpr_budget_ucb).mean()),
                               "scale_measured_median": float(np.median(sc[ri, ti]))})
                if ri == 0 and ti > 0:
                    big[name] = max(big.get(name, 0.0), est)
                k = int(smallest_k(np.bincount(ev[ui, ri, ti].ravel(), minlength=e.window + 1), e.alpha_window))
                for fi, f_ in enumerate(FAULTS):
                    v, vlo, vhi, _, _, bt, jk = ci((ft[fi, ui, ri, ti] >= k).sum(axis=1), ft.shape[-1])
                    keep[("pw", c, name, ri, ti, f_)] = (v, bt, jk)
                    rows_p.append({**b, "rule": name, "readout": READOUTS[ri], "t_rel": t_grid[ti], "fault": f_, "k": k,
                                   "power": v, "power_lo": vlo, "power_hi": vhi})
        worst.append({**b, **big})
    f3, ti = (0.3 if 0.3 in e.f_grid else e.f_grid[0]), t_grid.index(1e4)
    a = lambda c, r: keep[("fpr", c, r, 0, ti)]  # noqa: E731
    w = lambda c, r: keep[("pw", c, r, 0, ti, FAULTS[0])]  # noqa: E731
    cn, cp, rp = ("column", "nu", f3), ("column", "prog", f3), ("row", "prog", f3)
    end = f"f = {f3:g}, direct, t/t0 = 1e+04"
    cl = [("P1", f"false-alarm rate, exponent shared per column: comb_u - band_r, {end}", a(cn, "comb_u"), a(cn, "band_r")),
          ("P2", f"false-alarm rate, programming deviation shared per row: comb_um - comb_u, {end}", a(rp, "comb_um"), a(rp, "comb_u")),
          ("P3", f"window power, data line open, programming deviation shared per column: comb_um - band_r, {end}", w(cp, "comb_um"), w(cp, "band_r")),
          ("P4", f"window power of comb_um, data line open: programming deviation shared per column - baseline, {end}", w(cp, "comb_um"), w(("none", "none", 0.0), "comb_um"))]
    prim = []
    for pid, what, x, y in cl:
        est, bt, jk = x[0] - y[0], x[1] - y[1], x[2] - y[2]
        lo, hi = bca_interval(bt, est, [jk], e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": bca_p(bt, est, [jk])})
    for p, h in zip(prim, holm(np.array([p["p"] for p in prim]))):
        p["p_holm"] = float(h)
    for fn, rows in (("fpr.csv", rows_f), ("power.csv", rows_p), ("limits.csv", rows_l), ("primary.csv", prim)):
        write_csv(run_dir / fn, rows)
    return {"worst": worst, "primary": prim}


if __name__ == "__main__":
    sys.exit(main())
