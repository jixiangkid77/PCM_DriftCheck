#!/usr/bin/env python3
"""E8.4: the transient of E8.1 on the arrays of E3.1, with intervals, a detectable large fault
and the rules of E8.3.

E8.1 followed the excess alarm rate of a faulty stream over the healthy stream of the same
group after a fault appears, on the 20 arrays of E3, without intervals. Here the same
trajectories run on E3.1's 500 evaluation arrays with thresholds from its 500 calibration
arrays, for the band, the probe of the time point read before the fault, the EWMA rules
started from their healthy steady state and the CUSUM rules on the probe statistic, with
both readouts, for E4's one-device fault and for a checksum column that reads 0, appearing
abruptly or as a linear ramp.

Run from the project root:

    python experiments/E8.4/E8_4_transient_scale.py              (full run)
    python experiments/E8.4/E8_4_transient_scale.py --smoke      (pipeline check)

Outputs per run: results/E8.4/<runstamp>/{config.json, transient.csv, calibration.csv,
records/trajectories.npz}, logs/E8.4/E8.4_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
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

from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_1_backtest_scale import LIB_MODULES, build_array, percentile_interval  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E3_2_config import E32Config  # noqa: E402
from E3_2_ratio_robustness import build_laws  # noqa: E402
from E8_3_rule_comparison import (array_at, array_ratio, cusum_h, ewma_from, ewma_prev,  # noqa: E402
                                  ewma_stats, file_hashes, write_csv)
from E8_4_config import FAULTS, FORMS, READOUTS, RULES, E84Config  # noqa: E402


def cusum_alarms(x, k, h):
    """Alarm indicators (n, H) of E8.3's two-sided CUSUM with restart, S+ = S- = 0 before the first
    inference; x (n, H)."""
    n, H = x.shape
    sp = np.zeros(n)
    sm = np.zeros(n)
    al = np.zeros((n, H), bool)
    for j in range(H):
        xj = x[:, j]
        sp = np.maximum(0.0, (sp + xj) - k)
        sm = np.maximum(0.0, (sm - xj) - k)
        a = (sp > h) | (sm > h)
        al[:, j] = a
        sp[a] = 0.0
        sm[a] = 0.0
    return al


def ramp(H, T):
    """Share of the fault present at inference n = 0 ... H-1: 1 (abrupt) or min(1, (n + 1) / T)."""
    if T == 0:
        return np.ones(H)
    return np.minimum(1.0, (np.arange(H) + 1.0) / T)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E8.4")
    args = ap.parse_args()

    cfg, e3, e31, e32, e84 = E1Config(), E3Config(), E31Config(), E32Config(), E84Config()
    if args.smoke:
        e31 = dataclasses.replace(e31, n_mvm=300, n_boot=200)
        e32 = dataclasses.replace(e32, n_ref_mc=20_000)
        e84 = dataclasses.replace(e84, n_cal=20, n_eval=12, n_trials=200, t_list=(1.0, 1e2))
    p = physics_params(cfg)
    t_grid = list(e3.t_rel_grid)
    sig, m, c = e84.sigma_nu, e84.m, e84.c
    lam = c / m
    N, R, C = e31.n_mvm, cfg.R, cfg.C
    K = C // m
    H = e84.passes * N
    fpr0 = e3.fpr0
    inputs = [ROOT / "experiments" / n for n in (
        "E8.4/E8_4_transient_scale.py", "E8.4/E8_4_config.py", "E8.4/E8_4_protocol.md", "E8.4/independent/e84_check.py",
        "E8.3/E8_3_rule_comparison.py", "E8.3/E8_3_config.py", "E3.2/E3_2_ratio_robustness.py", "E3.2/E3_2_config.py",
        "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py", "E3/E3_config.py", "E3/E3_validity_domain_scan.py",
        "E1/E1_config.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py",
        "E10/E10_detection_bound.py", "E10/E10_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E8.4: input files missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    paths = io_utils.resolve_paths(args.out, exp="E8.4", suffix="_smoke" if args.smoke else "")
    run_dir, runstamp = paths.run_dir, paths.runstamp
    log = io_utils.get_logger("E8.4", paths.logs / f"E8.4_{runstamp}.log")
    plan = {"e31": json.loads(json.dumps(dataclasses.asdict(e31))), "e32": json.loads(json.dumps(dataclasses.asdict(e32))),
            "e84": json.loads(json.dumps(dataclasses.asdict(e84))), "rules": list(RULES),
            "faults": json.loads(json.dumps(FAULTS)), "forms": json.loads(json.dumps(FORMS)), "smoke": args.smoke}
    snap = io_utils.config_snapshot(e84, vars(args), {"runstamp": runstamp, "plan": plan,
                                                      "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
    for k_ in ("python", "numpy", "platform"):
        snap.pop(k_, None)
    io_utils.save_json(snap, run_dir / "config.json")
    (run_dir / "records").mkdir(exist_ok=True)
    tc = time.perf_counter()
    log.info("E8.4 run %s starting (smoke=%s, %d rules, %d readouts, %d faults, %d forms, horizon %d)", runstamp,
             args.smoke, len(RULES), len(READOUTS), len(FAULTS), len(FORMS), H)

    # ---------------- laws and calibration (E8.3's definitions) ------------------------------
    lw = build_laws((sig, m, c), e3, e32, p, t_grid)
    rho = {"ratio": np.asarray(lw["base"]["band_ratio"]), "direct": np.asarray(lw["base"]["band_direct"])}
    rho_p = {"ratio": np.asarray(lw["base"]["probe_ratio"]), "direct": np.asarray(lw["base"]["probe_direct"])}
    sig_p0 = float(lw["sig_abs"]["probe_direct"][0])
    store = {cl: [] for cl in ("plain", "probe", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10")}
    x0_cal = np.empty((e84.n_cal, K, N))
    for a in range(e84.n_cal):
        state, layout, X = build_array("b", sig, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs, cfg, e3, N)
        d = array_at(state, layout, X, 1.0, cfg)
        xbar = X.mean(axis=1, keepdims=True)
        z = d["r"]
        zp = d["r"] - xbar * d["P"][None, :]
        store["plain"].append(np.abs(z))
        store["probe"].append(np.abs(zp))
        for s_ in e84.ewma_shifts:
            ug, up = ewma_stats(z, s_, e84.ewma_passes)
            store[f"ewma_g{s_}"].append(np.abs(ug))
            store[f"ewma_p{s_}"].append(np.abs(up))
        x0_cal[a] = (zp / sig_p0).T
    theta = {cl: float(np.quantile(np.concatenate([x.ravel() for x in xs]), 1.0 - fpr0)) for cl, xs in store.items()}
    del store
    kval = {"cusum_probe": e84.cusum_k, "cusum_probe_k1": e84.cusum_k_large}
    h_star = {nm: cusum_h(x0_cal, kv, fpr0, e84) for nm, kv in kval.items()}
    del x0_cal
    log.info("calibration: theta0 %.10g, theta_probe %.10g, ewma k %s, sigma_p0 %.6g, h %s", theta["plain"],
             theta["probe"], {k_: round(v_, 6) for k_, v_ in theta.items() if k_.startswith("ewma")}, sig_p0,
             {k_: round(v_, 6) for k_, v_ in h_star.items()})
    cal_rows = [{"class": cl, "value": v_} for cl, v_ in theta.items()] + \
        [{"class": f"cusum_h_k{kval[nm]:g}", "value": v_} for nm, v_ in h_star.items()] + \
        [{"class": "sigma_p0", "value": sig_p0}]

    # ---------------- fault positions and bootstrap weights --------------------------------
    n_eval = e84.n_eval
    frng = np.random.default_rng(np.random.SeedSequence([e84.seed_base, e84.branch_fault]))
    trials = {}
    for fname, kind, size in FAULTS:
        if kind == "device":
            n_tr = e84.n_trials
            trials[fname] = {"aa": frng.integers(0, n_eval, n_tr), "rows": frng.integers(0, R, n_tr),
                             "cols": frng.integers(0, C, n_tr), "br": frng.integers(0, 2, n_tr),
                             "sg": np.where(frng.integers(0, 2, n_tr) == 0, 1.0, -1.0), "size": size}
        else:
            trials[fname] = {"aa": np.arange(n_eval)}
    brng = np.random.default_rng(np.random.SeedSequence([e84.seed_base, e84.branch_bootstrap]))
    we_all = np.stack([np.bincount(brng.integers(0, n_eval, n_eval), minlength=n_eval)
                       for _ in range(e31.n_boot)]).astype(np.float64)

    windows = [(a_, min(b_, H)) for a_, b_ in e84.windows if a_ < H]
    cum_pts = [q for q in e84.cum_points if q <= H]
    rows, traj, ok_static, healthy_cnt = [], {}, True, {}
    for t in e84.t_list:
        ti = t_grid.index(t)
        L = math.log(t)
        tct = time.perf_counter()
        cur = {}
        cnt_band = {ro: np.zeros((n_eval, K), np.int64) for ro in READOUTS}
        for a in range(n_eval):
            state, layout, X = build_array("b", sig, m, c, a, e31.branch_eval_device, e31.branch_eval_inputs, cfg, e3, N)
            d = array_at(state, layout, X, t, cfg)
            xbar = X.mean(axis=1)
            for ro in READOUTS:
                sc = d["s"] if ro == "ratio" else 1.0
                cnt_band[ro][a] = (np.abs(sc * d["r"]) > theta["plain"] * rho[ro][ti]).sum(axis=0)
            dev = {}
            for fname, tr in trials.items():
                if "rows" not in tr:
                    continue
                sel = np.flatnonzero(tr["aa"] == a)
                rr_, j = tr["rows"][sel], tr["cols"][sel]
                pcol = np.where(tr["br"][sel] == 0, layout.pos_cols[j], layout.neg_cols[j])
                dev[fname] = (sel, state.g0[rr_, pcol], state.nu[rr_, pcol], X[:, rr_].T.copy())
            cur[a] = {"r": d["r"], "P": d["P"], "s": d["s"], "xbar": xbar, "yck0": d["yck"][:, 0],
                      "pyck0": d["pyck0"], "dev": dev,
                      "msq": {ro: ((d["s"] if ro == "ratio" else 1.0) * d["r"]) ** 2 for ro in READOUTS}}
            for ro in READOUTS:
                cur[a]["msq"][ro] = cur[a]["msq"][ro].mean(axis=1)
        healthy_cnt[t] = cnt_band
        for fname, kind, size in FAULTS:
            tr = trials[fname]
            n_tr = len(tr["aa"])
            if kind == "device":
                gi = tr["cols"] // m
                delta = np.empty(n_tr)
                xi = np.empty((n_tr, N))
                for a, ca in cur.items():
                    sel, g0, nu, xr = ca["dev"][fname]
                    if sel.size == 0:
                        continue
                    bsign = np.where(tr["br"][sel] == 0, 1.0, -1.0)
                    g_new = np.maximum(g0 + tr["sg"][sel] * size, cfg.g0_floor)
                    delta[sel] = bsign * (g_new - g0) * np.exp(-nu * L)
                    xi[sel] = xr
            else:
                gi = np.zeros(n_tr, int)
            sums = {}
            for c0 in range(0, n_tr, e84.chunk):
                idx = np.arange(c0, min(c0 + e84.chunk, n_tr))
                arr_of = tr["aa"][idx]
                r_g = np.stack([cur[int(a)]["r"][:, g] for a, g in zip(arr_of, gi[idx])])
                P_h = np.array([cur[int(a)]["P"][g] for a, g in zip(arr_of, gi[idx])])
                xb = np.stack([cur[int(a)]["xbar"] for a in arr_of])
                s_a = np.array([cur[int(a)]["s"] for a in arr_of])
                if kind == "device":
                    chg = -lam * xi[idx] * delta[idx, None]          # change of the residual when fully present
                else:
                    chg = -np.stack([cur[int(a)]["yck0"] for a in arr_of])
                for ro in READOUTS:
                    sc = s_a[:, None] if ro == "ratio" else np.ones((len(idx), 1))
                    msq = np.stack([cur[int(a)]["msq"][ro] for a in arr_of])
                    z1 = sc * r_g                                     # one pass, healthy
                    zp1 = sc * (r_g - xb * P_h[:, None])
                    zh = np.tile(z1, (1, e84.passes))
                    zph = np.tile(zp1, (1, e84.passes))
                    chg_t = np.tile(sc * chg, (1, e84.passes))
                    msq_t = np.tile(msq, (1, e84.passes))
                    for form, T in FORMS:
                        gr = ramp(H, T)[None, :]
                        zf = zh + gr * chg_t
                        zpf = zph + gr * chg_t
                        al = {}
                        thr = theta["plain"] * rho[ro][ti]
                        al["band"] = (np.abs(zf) > thr, np.abs(zh) > thr)
                        thr = theta["probe"] * rho_p[ro][ti]
                        al["probe"] = (np.abs(zpf) > thr, np.abs(zph) > thr)
                        for s_ in e84.ewma_shifts:
                            vg0 = ewma_prev(z1 * z1, s_, e84.ewma_passes)[:, :1]
                            vp0 = ewma_prev(msq, s_, e84.ewma_passes)[:, :1]
                            kg, kp = theta[f"ewma_g{s_}"], theta[f"ewma_p{s_}"]
                            vf = ewma_from(zf * zf, s_, vg0)
                            vh = ewma_from(zh * zh, s_, vg0)
                            al[f"ewma_g{s_}"] = (np.abs(zf) / np.sqrt(vf) > kg, np.abs(zh) / np.sqrt(vh) > kg)
                            qf = msq_t + (zf * zf - zh * zh) / K
                            vf = ewma_from(qf, s_, vp0)
                            vh = ewma_from(msq_t, s_, vp0)
                            al[f"ewma_p{s_}"] = (np.abs(zf) / np.sqrt(vf) > kp, np.abs(zh) / np.sqrt(vh) > kp)
                        for nm, kv in kval.items():
                            den = sig_p0 * rho_p[ro][ti]
                            al[nm] = (cusum_alarms(zpf / den, kv, h_star[nm]), cusum_alarms(zph / den, kv, h_star[nm]))
                        for nm in RULES:
                            af, ah = al[nm]
                            if form == "abrupt" and nm in ("band", "probe"):
                                ok_static &= all(np.array_equal(af[:, :N], af[:, q * N:(q + 1) * N]) and
                                                 np.array_equal(ah[:, :N], ah[:, q * N:(q + 1) * N])
                                                 for q in range(1, e84.passes))
                            ex = af.astype(np.int16) - ah.astype(np.int16)
                            key = (t, ro, fname, form, nm)
                            s_ = sums.setdefault(key, {"traj": np.zeros(H), "win": [], "cum": [], "arr": [],
                                                       "first_f": [], "first_h": []})
                            s_["traj"] += ex.sum(axis=0)
                            s_["win"].append(np.stack([ex[:, a_:b_].sum(axis=1) for a_, b_ in windows], axis=1))
                            cs = np.cumsum(ex, axis=1)
                            s_["cum"].append(np.stack([cs[:, q - 1] for q in cum_pts], axis=1))
                            s_["arr"].append(arr_of)
                            s_["first_f"].append(np.where(af.any(axis=1), af.argmax(axis=1), H))
                            s_["first_h"].append(np.where(ah.any(axis=1), ah.argmax(axis=1), H))
            for key, s_ in sums.items():
                arr = np.concatenate(s_["arr"]).astype(np.int64)
                win = np.concatenate(s_["win"]).astype(np.float64)
                cum = np.concatenate(s_["cum"]).astype(np.float64)
                ff, fh = np.concatenate(s_["first_f"]), np.concatenate(s_["first_h"])
                nt = len(arr)
                tag = "t{:g}__{}__{}__{}__{}".format(*key)
                traj[tag + "__excess"] = s_["traj"] / nt
                traj[tag + "__arr"] = arr.astype(np.int32)
                traj[tag + "__win"] = win.astype(np.int32)
                traj[tag + "__cum"] = cum.astype(np.int32)
                traj[tag + "__first_f"] = ff.astype(np.int32)
                traj[tag + "__first_h"] = fh.astype(np.int32)
                row = {"sigma_nu": sig, "m": m, "c": c, "t_rel": key[0], "readout": key[1], "fault": key[2],
                       "form": key[3], "ramp_T": dict(FORMS)[key[3]], "rule": key[4], "n_trials": nt, "horizon": H,
                       "interval": "eval_only_thresholds_fixed"}
                for wi, (a_, b_) in enumerate(windows):
                    e_, bt, _ = array_ratio(arr, win[:, wi], we_all, n_eval)
                    lo, hi = percentile_interval(bt, e31.ci_level)
                    nm_ = f"excess_rate_{a_}_{b_}"
                    row[nm_], row[nm_ + "_lo"], row[nm_ + "_hi"] = e_ / (b_ - a_), lo / (b_ - a_), hi / (b_ - a_)
                for qi, q in enumerate(cum_pts):
                    e_, bt, _ = array_ratio(arr, cum[:, qi], we_all, n_eval)
                    lo, hi = percentile_interval(bt, e31.ci_level)
                    nm_ = f"excess_alarms_{q}"
                    row[nm_], row[nm_ + "_lo"], row[nm_ + "_hi"] = e_, lo, hi
                for q in (16, 256, 4096):
                    if q <= H:
                        row[f"first_within_{q}"] = float((ff < q).mean())
                        row[f"first_within_{q}_fault_free"] = float((fh < q).mean())
                rows.append(row)
        del cur
        log.info("t/t0 %g done (%.1f s)", t, time.perf_counter() - tct)

    traj["t_list"] = np.asarray(e84.t_list)
    traj["w_eval"] = we_all.astype(np.int16)
    for t, cb in healthy_cnt.items():
        for ro, v_ in cb.items():
            traj[f"healthy_band_counts__t{t:g}__{ro}"] = v_.astype(np.int32)
    tmp = run_dir / "records" / "trajectories.tmp.npz"
    np.savez_compressed(tmp, **traj)
    tmp.replace(run_dir / "records" / "trajectories.npz")
    with open(run_dir / "transient.csv", "w", newline="", encoding="utf-8") as fh:
        keys = list(dict.fromkeys(k_ for r in rows for k_ in r))
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    write_csv(run_dir / "calibration.csv", cal_rows)
    log.info("written: transient.csv (%d rows), calibration.csv (%d), records/trajectories.npz (%d arrays)", len(rows),
             len(cal_rows), len(traj))
    for r in rows:
        if r["form"] == "abrupt" and r["readout"] == "ratio":
            log.info("t/t0 %g %s %s: excess rate first 16 %.4f, 1024-4096 %s; excess alarms at %d %.2f [%.2f, %.2f]",
                     r["t_rel"], r["fault"], r["rule"], r["excess_rate_0_16"],
                     f"{r['excess_rate_1024_4096']:.4f}" if "excess_rate_1024_4096" in r else "-", cum_pts[-1],
                     r[f"excess_alarms_{cum_pts[-1]}"], r[f"excess_alarms_{cum_pts[-1]}_lo"],
                     r[f"excess_alarms_{cum_pts[-1]}_hi"])
    log.info("R1 the band and the probe of an abrupt fault give the same alarms in every pass: %s",
             "PASS" if ok_static else "FAIL")
    ok_r0 = True
    if args.smoke:
        log.info("R0 reproduction of E8.3 and E3.1: not applicable to a smoke run")
    else:
        f83 = ROOT / "results" / "E8.3" / e84.r0_e83_run / "calibration.csv"
        f31 = ROOT / "results" / "E3.1" / e84.r0_e31_run / "counts" / f"b_s{sig:g}_m16_c1_ratio.npz"
        if not (f83.exists() and f31.exists()):
            log.info("R0 reproduction: NOT RUN (records not found)")
            ok_r0 = False
        else:
            ref = {r["class"]: float(r["value"]) for r in csv.DictReader(open(f83, encoding="utf-8"))
                   if float(r["sigma_nu"]) == sig and r["eval_first"] == "0" and r["readout"] == "both"}
            mine = dict(theta)
            mine.update({f"cusum_h_k{kval[nm]:g}": v_ for nm, v_ in h_star.items()})
            same_cal = all(ref.get(k_) == v_ for k_, v_ in mine.items())
            z31 = np.load(f31)
            same_cnt = all(np.array_equal(healthy_cnt[t]["ratio"], z31["cnt"][:n_eval, t_grid.index(t)])
                           for t in e84.t_list)
            ok_r0 = bool(same_cal and same_cnt)
            log.info("R0 calibration equal to E8.3 run %s (%d values): %s; healthy band counts equal to E3.1 run %s "
                     "(arrays 0 ... %d, %d time points): %s", e84.r0_e83_run, len(mine), same_cal, e84.r0_e31_run,
                     n_eval - 1, len(e84.t_list), same_cnt)
        log.info("R0 reproduction of E8.3 and E3.1: %s", "PASS" if ok_r0 else "FAIL")
    h1 = file_hashes(inputs)
    ok_in = h1 == h0
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E8.4 run %s complete in %.1f s; every number above traces to %s", runstamp, time.perf_counter() - tc,
             run_dir)
    return 0 if (ok_static and ok_r0 and ok_in) else 1


if __name__ == "__main__":
    sys.exit(main())
