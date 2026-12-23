#!/usr/bin/env python3
"""E6.5: the probe-corrected band and CUSUM in hardware, at the design point of the trained network.

The checker of one tile takes one group per clock. The probe residual of every group, divided by the
mean input code of the probe, is stored as a coefficient; an inference is corrected by the product
of its own mean input code and the coefficient. The band, the CUSUM reference and the CUSUM limit are
three registers, written with the coefficients whenever the probe is read, so that no evaluator of
rho(t) is needed in the tile.
  B  integer model of the checker against the float rule comb_pm of E14.1 on its 560 arrays:
     false-alarm rate, window decisions, detection of five faults
  F  RTL against the integer model on inferences of the trained network
  S  synthesis, timing and a power estimate in sky130 (E6.1's flow), with E6.1's checker as control

Run from the project root:

    python experiments/E6.5/E6_5_probe_checker.py              (full run)
    python experiments/E6.5/E6_5_probe_checker.py --smoke      (pipeline check)

Outputs per run: results/E6.5/<runstamp>/{config.json, codes.csv, fpr.csv, detection.csv, area.json,
rtl/, synth/, records/counts.npz}, logs/E6.5/E6.5_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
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
from E3_1_backtest_scale import LIB_MODULES  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import E11Config  # noqa: E402
from E14_config import E14Config  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_config as cfg141  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E6_5_config import (E14_1_RUN, E6_1_CONTROL, FAULTS, GE_UM2, LIBERTY, RULE, VARIANTS, E65Config)  # noqa: E402

EXP = "E6.5"
RUN141 = ROOT / "results" / "E14.1" / E14_1_RUN
UI = [r[0] for r in cfg141.RULES].index(RULE)
PM = cfg141.STATS.index("pm")
REC_KEYS = ("q", "p_m", "P", "s0", "theta0", "rho", "ev_w", "ft_w", "group")


def checker(N, amp, coef, lim, e):
    """Integer model: alarms (n x M) of the checker for residuals N (n x M, units of the data step over
    16), mean input codes amp (n), coefficients coef (M) and limits lim = (band, reference, CUSUM)."""
    sh = e.fq - e.fu
    u = (N << e.fu) - ((amp[:, None] * coef[None] + (1 << (sh - 1))) >> sh)
    al = np.abs(u) > lim[0]
    sp, sn = np.zeros(N.shape[1], np.int64), np.zeros(N.shape[1], np.int64)
    for i in range(len(N)):
        ap, an = sp + u[i] - lim[1], sn - u[i] - lim[1]
        a = al[i]
        a |= (ap > lim[2]) | (an > lim[2])
        sp = np.where(a | (ap < 0), 0, ap)
        sn = np.where(a | (an < 0), 0, an)
    return al


def design(rec, d, ti, e):
    """Coefficients and limits of array d of a block at time index ti."""
    unit = float(rec["q"][0]) / 16.0
    p = rec["P"][0, cfg141.PROBES.index("mean"), 0, 0, ti, d]
    a_p = np.rint(rec["p_m"] * 255.0).sum() / 128.0
    coef = np.rint(p / unit / a_p * 2 ** e.fq).astype(np.int64)
    s = rec["s0"][PM, 0, 0, d] * rec["rho"][PM, 0, 0, ti] / unit * 2 ** e.fu
    h, c = rec["theta0"][UI, :, 0, 0, d]
    return coef, np.rint(np.array([c, 0.35, h]) * s).astype(np.int64)


def array_codes(prep, rec, bi, d, tis, e1, e14, e9, t_grid):
    """Codes of the columns of array d at the time indices tis; codes of the faulty group per fault."""
    dev = MODELS[e14.model]
    Wb = prep[f"W{bi}"].astype(np.float64)
    R, C = Wb.shape
    K, m = C // e14.m, e14.m
    ages, i_now, _ = e141.age_list(t_grid)
    arr, st = e141.array_state(Wb, dev, e14, e9, np.random.SeedSequence([e1.seed_base, 1, bi, d]), ages)
    fp = e141.fault_plan(bi, d, R, K, m, e1)
    codes_x = prep[f"Xe{bi}"][d].astype(np.int64)
    X, q, g = codes_x / 255.0, float(rec["q"][0]), fp["g"]
    out = {}
    for ti in tis:
        S = st[i_now[ti]]
        y = X @ (S["Rp"] - S["Rn"])
        cd, ck = e141.codes(y[:, :C], q, 8).astype(np.int64), e141.codes(y[:, C:], q / 4.0, 10).astype(np.int64)
        faulty = []
        for name in FAULTS:
            D, k_ = cd[:, g * m:(g + 1) * m].copy(), ck[:, g].copy()
            if name.startswith("adc_"):
                b, v = map(int, name.split("_")[1:])
                D[:, fp["j1"]] = e141.stuck_code(D[:, fp["j1"]], b, v)
            else:
                for j, (rd, _, _) in e141.faulty_columns(name, S, arr["gt_p"], fp, C, m, e14.g_min).items():
                    if j == m:
                        k_ = e141.codes(X @ rd, q / 4.0, 10).astype(np.int64)
                    else:
                        D[:, j] = e141.codes(X @ rd, q, 8)
            faulty.append((D, k_))
        out[ti] = (cd, ck, faulty)
    return codes_x, out, g


def worker(arg):
    bi, e, e1, e14, t_grid, prep_path = arg
    prep = np.load(prep_path)
    with np.load(RUN141 / "records" / f"block_{bi}.npz") as Z:
        rec = {k_: Z[k_] for k_ in REC_KEYS}
    tis = [t_grid.index(t) for t in e.t]
    K = prep[f"W{bi}"].shape[1] // e14.m
    D, nw = e1.draws, prep[f"Xe{bi}"].shape[1] // e.window
    ev, ft = np.zeros((len(tis), D, nw, K), np.uint8), np.zeros((len(FAULTS), len(tis), D, nw), np.uint8)
    rows = []
    for d in range(D):
        cx, codes, g = array_codes(prep, rec, bi, d, tis, e1, e14, E9Config(), t_grid)
        amp = (cx.sum(axis=1) + 64) >> 7
        for i, ti in enumerate(tis):
            cd, ck, faulty = codes[ti]
            coef, lim = design(rec, d, ti, e)
            N = np.concatenate([4 * ck - cd.reshape(len(cd), K, -1).sum(axis=2)] +
                               [(4 * k_ - D_.sum(axis=1))[:, None] for D_, k_ in faulty], axis=1)
            al = checker(N, amp, np.concatenate([coef, np.full(len(FAULTS), coef[g])]), lim, e)
            w = al.reshape(nw, e.window, -1).sum(axis=1)
            ev[i, d], ft[:, i, d] = w[:, :K], w[:, K:].T
            rows.append({"block": bi, "draw": d, "t_rel": t_grid[ti], "coef_abs_max": int(np.abs(coef).max()), "band": int(lim[0]),
                         "reference": int(lim[1]), "cusum": int(lim[2]), "amp_mean": float(amp.mean()), "amp_max": int(amp.max()),
                         "r_abs_max": int(np.abs(N).max())})
    return bi, ev, ft, rec["ev_w"][UI, 0, 0][tis], rec["ft_w"][[cfg141.FAULTS.index(f) for f in FAULTS]][:, UI, 0, 0][:, tis], rows


def rtl_vectors(cases, prep, e, e1, e14, t_grid, kdec, rdir):
    """Vector files of the testbench: coefficients and limits, input codes, codes and expected alarms."""
    ti = t_grid.index(e.rtl_t)
    n, M = e.rtl_inferences, 1 << e.logm
    fc, fx, fv = [], [], []
    tot = 0
    hexs = lambda v, w: int(v) & ((1 << w) - 1)  # noqa: E731
    for ci, (bi, d) in enumerate(cases):
        with np.load(RUN141 / "records" / f"block_{bi}.npz") as Z:
            rec = {k_: Z[k_] for k_ in REC_KEYS}
        cx, codes, g = array_codes(prep, rec, bi, d, [ti], e1, e14, E9Config(), t_grid)
        cd, ck, faulty = codes[ti]
        cx, cd, ck = cx[:n], cd[:n].copy(), ck[:n].copy()
        if ci % 2 == 1:
            D_, k_ = faulty[FAULTS.index("data_line_open")]
            cd[:, g * M:(g + 1) * M], ck[:, g] = D_[:n], k_[:n]
        K = ck.shape[1]
        coef, lim = design(rec, d, ti, e)
        N = 4 * ck - cd.reshape(n, K, M).sum(axis=2)
        al = checker(N, (cx.sum(axis=1) + 64) >> 7, coef, lim, e)
        tot += int(al.sum())
        rep = np.zeros((n, K), int)
        for w in range(e.window - 1, n):                              # the report of the last complete window
            j = (w + 1) // e.window
            rep[w] = al[(j - 1) * e.window:j * e.window].sum(axis=0) >= kdec
        fc += [f"{hexs(c, e.wq):x}" for c in coef] + [f"{(int(lim[0]) << 2 * e.wt) | (int(lim[1]) << e.wt) | int(lim[2]):x}"]
        for i in range(n):
            for k0 in range(0, 128, 8):
                fx.append(f"{sum(int(cx[i, k0 + j]) << (8 * j) for j in range(8)):x}")
            for k in range(K):
                y = sum(hexs(cd[i, k * M + j], e.bd) << (e.bd * j) for j in range(M))
                flags = int(rep[i, k]) << 1 | int(al[i, k])
                fv.append(f"{((flags << e.bc | hexs(ck[i, k], e.bc)) << (M * e.bd)) | y:x}")
    for name, v in (("coef.hex", fc), ("x.hex", fx), ("vec.hex", fv)):
        (rdir / name).write_text("\n".join(v) + "\n", encoding="utf-8")
    return tot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E6.5")
    args = ap.parse_args()
    e = E65Config()
    p141 = json.loads((RUN141 / "config.json").read_text(encoding="utf-8"))["plan"]
    tup = lambda v: tuple(map(tup, v)) if isinstance(v, list) else v  # noqa: E731
    e1 = cfg141.E141Config(**{k_: tup(v) for k_, v in p141["e14_1"].items()})
    e14 = E14Config(**{k_: tup(v) for k_, v in p141["e14"].items()})
    t_grid = p141["t_grid"]
    if args.smoke:
        e = dataclasses.replace(e, n_boot=200, rtl_cases=2, rtl_inferences=200)
    inputs = [ROOT / "experiments" / n for n in (
        "E6.5/E6_5_probe_checker.py", "E6.5/E6_5_config.py", "E6.5/E6_5_protocol.md", "E6.5/independent/e65_check.py",
        "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py", "E14/E14_workload.py", "E14/E14_config.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py")] + \
        [ROOT / n for n in ("rtl/E6.5/probe_checker.v", "rtl/E6.5/input_sum.v", "tb/E6.5/tb_probe_checker.v", "rtl/E6/drift_checker.v",
                            "rtl/E6/pwl_band.v", "rtl/E6/checker_top.v", "rtl/E6/pwl_case.vh")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")] + [RUN141 / "config.json"]
    h0 = net14.file_hashes(inputs)
    if None in h0.values() and not args.smoke:
        print("E6.5: inputs missing: " + ", ".join(k_ for k_, v in h0.items() if v is None), file=sys.stderr)
        return 1
    paths = io_utils.resolve_paths(args.out, exp=EXP, suffix="_smoke" if args.smoke else "")
    run_dir, stamp = paths.run_dir, paths.runstamp
    log = io_utils.get_logger(EXP, paths.logs / f"{EXP}_{stamp}.log")
    nb = sum(1 for _ in (RUN141 / "records").glob("block_*.npz"))
    todo = list(range(nb)) if not args.smoke else sorted({nb // 2, nb - 1})
    log.info("%s run %s starting (smoke=%s, %d blocks of E14.1 run %s)", EXP, stamp, args.smoke, len(todo), E14_1_RUN)
    plan = json.loads(json.dumps({"e6_5": dataclasses.asdict(e), "e14_1_run": E14_1_RUN, "rule": RULE, "faults": FAULTS,
                                  "variants": VARIANTS, "blocks": todo, "smoke": args.smoke}))
    snap = io_utils.config_snapshot(e, vars(args), {"runstamp": stamp, "plan": plan, "pcm_drift_version": pcm_drift.__version__,
                                                    "input_sha256": h0})
    for k_ in ("python", "numpy", "platform"):
        snap.pop(k_, None)
    io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    for sub in ("records", "rtl", "synth", "partial"):
        (run_dir / sub).mkdir(exist_ok=True)
    prep_path = RUN141 / "partial" / "prep.npz"
    if not prep_path.exists():
        prep_path = run_dir / "partial" / "prep.npz"
        np.savez(prep_path, **e141.prepare(e1, e14, E9Config(), E11Config(), t_grid, False)[0])
        log.info("inputs of E14.1 computed again")
    # B: integer model on every array
    res, rows = {}, []
    with mp.get_context("fork").Pool(e.workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(worker, [(b, e, e1, e14, t_grid, str(prep_path)) for b in todo]):
            res[r[0]] = r[1:5]
            rows += r[5]
    rows.sort(key=lambda r: (r["block"], r["draw"], r["t_rel"]))
    net14.write_csv(run_dir / "codes.csv", rows)
    np.savez_compressed(run_dir / "records" / "counts.npz", **{f"{n}_{b}": v for b in todo for n, v in zip(("ev", "ft", "ev_float", "ft_float"), res[b])})
    mx = {k_: max(r[k_] for r in rows) for k_ in ("coef_abs_max", "band", "reference", "cusum", "amp_max", "r_abs_max")}
    fits = mx["coef_abs_max"] < 1 << (e.wq - 1) and max(mx["band"], mx["reference"], mx["cusum"]) < 1 << e.wt and mx["amp_max"] < 1 << e.wa \
        and mx["r_abs_max"] < 1 << (e.bd + e.logm)
    log.info("B: largest codes %s; every one fits its width: %s", mx, fits)
    n_b = len(todo)
    idx = np.random.default_rng(np.random.SeedSequence([e.seed, 11])).integers(0, n_b, (e.n_boot, n_b))
    ci = lambda num, den: net14.ratio_ci(np.asarray(num, float), np.asarray(den, float), idx, e)  # noqa: E731
    from E3_1_backtest_scale import bca_interval
    den = [res[b][0][0].size * e.window for b in todo]
    names = [r[0] for r in cfg141.RULES]
    hist = np.zeros(e.window + 1, np.int64)
    for b in range(nb):
        with np.load(RUN141 / "records" / f"block_{b}.npz") as Z:
            hist += np.bincount(Z["cal_w"][names.index(RULE), 0, 0].ravel(), minlength=e.window + 1)
    kdec = int(e141.smallest_k(hist, e.alpha_window))
    rows_f, rows_d, g2 = [], [], 0.0
    for i, t in enumerate(e.t):
        a = ci([res[b][0][i].sum(dtype=np.int64) for b in todo], den)
        f = ci([res[b][2][i].sum(dtype=np.int64) for b in todo], den)
        lo, hi = bca_interval(a[5] - f[5], a[0] - f[0], [a[6] - f[6]], e.level)
        g2 = max(g2, abs(a[0] - f[0]))
        rep = [float(np.mean(np.concatenate([(res[b][j][i] >= kdec).ravel() for b in todo]))) for j in (0, 2)]
        rows_f.append({"t_rel": t, "fpr_checker": a[0], "fpr_checker_lo": a[1], "fpr_checker_hi": a[2], "fpr_float": f[0],
                       "difference": a[0] - f[0], "difference_lo": lo, "difference_hi": hi, "k_decision": kdec,
                       "reports_checker": rep[0], "reports_float": rep[1]})
        km = [int(e141.smallest_k(sum(np.bincount(res[b][j][i].ravel(), minlength=e.window + 1) for b in todo), e.alpha_window)) for j in (0, 2)]
        for fi, fn in enumerate(FAULTS):
            dw = [res[b][1][fi, i].size for b in todo]
            v = [ci([(res[b][j][fi, i] >= k).sum() for b in todo], dw) for j, k in ((1, km[0]), (3, km[1]))]
            lo, hi = bca_interval(v[0][5] - v[1][5], v[0][0] - v[1][0], [v[0][6] - v[1][6]], e.level)
            rows_d.append({"t_rel": t, "fault": fn, "k_checker": km[0], "k_float": km[1], "power_checker": v[0][0], "power_lo": v[0][1],
                           "power_hi": v[0][2], "power_float": v[1][0], "difference": v[0][0] - v[1][0], "difference_lo": lo,
                           "difference_hi": hi})
        log.info("B t/t0 %g: false-alarm rate %.5f, float %.5f (difference %+.5f, %+.5f to %+.5f); reports with k = %d: %.4f, float %.4f",
                 t, a[0], f[0], a[0] - f[0], rows_f[-1]["difference_lo"], rows_f[-1]["difference_hi"], kdec, *rep)
    net14.write_csv(run_dir / "fpr.csv", rows_f)
    net14.write_csv(run_dir / "detection.csv", rows_d)
    log.info("B: largest difference of the window power to the float rule %.4f", max(abs(r["difference"]) for r in rows_d))

    def tool(argv, cwd=ROOT):
        return subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True)

    # F: RTL against the integer model
    g1 = None
    prep = np.load(prep_path)
    wide = [b for b in todo if prep[f"W{b}"].shape[1] == 128]
    pick = [(wide[(i * len(wide)) // e.rtl_cases], i % e1.draws) for i in range(e.rtl_cases)]
    n_al = rtl_vectors(pick, prep, e, e1, e14, t_grid, kdec, run_dir / "rtl")
    if shutil.which("iverilog"):
        cc = tool(["iverilog", "-g2005-sv", "-o", str(run_dir / "rtl" / "sim"), f"-DNCASE={len(pick)}", f"-DNINF={e.rtl_inferences}",
                   f"-Ptb_probe_checker.KDEC={kdec}", str(ROOT / "tb/E6.5/tb_probe_checker.v"), str(ROOT / "rtl/E6.5/probe_checker.v"),
                   str(ROOT / "rtl/E6.5/input_sum.v")])
        if cc.returncode != 0:
            raise RuntimeError(f"iverilog: {cc.stderr[-800:]}")
        rs = tool(["vvp", "sim"], cwd=run_dir / "rtl")
        out = re.sub(r"^\S*/(tb/)", r"\1", rs.stdout + rs.stderr, flags=re.M)
        (run_dir / "rtl" / "sim.txt").write_text(out, encoding="utf-8")
        (run_dir / "rtl" / "sim").unlink(missing_ok=True)
        mr = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", out)
        g1 = (int(mr.group(1)), int(mr.group(2))) if mr else None
        log.info("F: RTL against the integer model, arrays %s at t/t0 %g: %s (%d alarms)", pick, e.rtl_t,
                 f"{g1[0]} mismatches of {g1[1]} vectors" if g1 else "no result line", n_al)
    else:
        log.info("F: not run (iverilog not found)")

    # S: synthesis, timing, power
    area, sdir = {}, run_dir / "synth"
    for tag, top, files, params in VARIANTS:
        if not shutil.which("yosys"):
            log.info("S %s: not run (yosys not found)", tag)
            continue
        params = tuple(params) + ((("KDEC", kdec),) if top == "probe_checker" else ())
        out_v = (sdir / f"{tag}.v").relative_to(ROOT)
        (sdir / f"{tag}.ys").write_text("\n".join([
            "read_verilog " + " ".join(f"rtl/{f}" for f in files), f"chparam {' '.join(f'-set {k_} {v}' for k_, v in params)} {top}",
            f"hierarchy -top {top}", f"synth -top {top}", f"dfflibmap -liberty {LIBERTY}", f"abc -liberty {LIBERTY}", "opt_clean",
            f"stat -liberty {LIBERTY}", f"write_verilog -noattr {out_v}"]) + "\n", encoding="utf-8", newline="\n")
        rr = tool(["yosys", "-q", "-s", str((sdir / f"{tag}.ys").relative_to(ROOT)), "-l", str((sdir / f"{tag}.log").relative_to(ROOT))])
        if rr.returncode != 0:
            raise RuntimeError(f"yosys {tag}: {(rr.stderr or rr.stdout)[-600:]}")
        txt = (sdir / f"{tag}.log").read_text(encoding="utf-8")
        cells = int(re.findall(r"Number of cells:\s+(\d+)", txt)[-1])
        um2 = float(re.findall(r"Chip area for (?:top )?module .*?: ([0-9.]+)", txt)[-1])
        last = txt.split("Printing statistics")[-1].split("=== design hierarchy ===")[0]
        nff = sum(int(x) for x in re.findall(r"sky130_fd_sc_hd__(?:df|dl|edf|sdf)\w+\s+(\d+)", last))
        area[tag] = {"parameters": dict(params), "cells": cells, "area_um2": um2, "GE": um2 / GE_UM2, "flip_flops": nff}
        if shutil.which("sta"):
            (sdir / f"sta_{tag}.tcl").write_text("\n".join([
                f"read_liberty {LIBERTY}", f"read_verilog {out_v}", f"link_design {top}",
                f"create_clock -name clk -period {e.clock_ns:g} [get_ports clk]", "set_input_delay 0 -clock clk [all_inputs]",
                "set_output_delay 0 -clock clk [all_outputs]", "report_checks -path_delay max -digits 3", "report_worst_slack -max -digits 3",
                f"set_power_activity -input -activity {e.activity:g}", "report_power -digits 4", "exit"]) + "\n", encoding="utf-8", newline="\n")
            rs = tool(["sta", str((sdir / f"sta_{tag}.tcl").relative_to(ROOT))])
            txt = rs.stdout + rs.stderr
            (sdir / f"sta_{tag}.txt").write_text(txt, encoding="utf-8")
            mm = re.findall(r"worst slack(?:\s+max)?\s+(-?[0-9.]+)", txt)
            pw = re.findall(r"^Total\s+\S+\s+\S+\s+\S+\s+(\S+)", txt, flags=re.M)
            if mm:
                area[tag].update({"worst_slack_ns": float(mm[-1]), "fmax_mhz": 1000.0 / (e.clock_ns - float(mm[-1]))})
            if pw:
                area[tag]["power_mw"] = 1000.0 * float(pw[-1])
        log.info("S %s: cells %d, area %.4f um2, %.1f GE, flip-flops %d%s%s", tag, cells, um2, um2 / GE_UM2, nff,
                 f", worst slack {area[tag]['worst_slack_ns']:.3f} ns, Fmax {area[tag]['fmax_mhz']:.1f} MHz" if "worst_slack_ns" in area[tag] else "",
                 f", power {area[tag]['power_mw']:.3f} mW at {1000 / e.clock_ns:g} MHz" if "power_mw" in area[tag] else "")
    io_utils.save_json(area, run_dir / "area.json")
    if area:
        c = area["checker_top_8_4_nsl5"]
        log.info("R0b: control equals E6.1 (%d cells, %.4f um2, slack %.3f ns): %s", E6_1_CONTROL["cells"], E6_1_CONTROL["area_um2"], E6_1_CONTROL["slack_ns"],
                 c["cells"] == E6_1_CONTROL["cells"] and abs(c["area_um2"] - E6_1_CONTROL["area_um2"]) < 0.01 and
                 abs(c.get("worst_slack_ns", E6_1_CONTROL["slack_ns"]) - E6_1_CONTROL["slack_ns"]) < 0.001)
    log.info("G1 (RTL equals the integer model): %s", g1 is not None and g1[0] == 0)
    log.info("G2 (false-alarm rate within %.4f of the float rule at every age): %s (largest %.5f)", e.g2_fpr, g2 <= e.g2_fpr, g2)
    log.info("G3 (setup met at %.0f ns): %s", e.clock_ns, all(v.get("worst_slack_ns", -1.0) >= 0.0 for v in area.values()) if area else "not run")
    log.info("%s run %s finished (%.0f s)", EXP, stamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
