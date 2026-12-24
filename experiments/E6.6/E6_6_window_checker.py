#!/usr/bin/env python3
"""E6.6: the rule of E15.1 (one probe, spread per group, running sum and sum of squares of a window) in
hardware.

  B  integer model of the checker against the float rule on the arrays of E15.1: windows reported,
     five faults; the self-test on every array
  F  RTL against the integer model on inferences of the trained network
  R  every register bit of the checker stuck at 0 and at 1: what it does to the reports, and whether the
     self-test finds it
  S  synthesis, timing and a power estimate in sky130 (E6.1's flow), with E6.1's checker as control, and
     the monitor of the converter bits of E12.2

Run from the project root:

    python experiments/E6.6/E6_6_window_checker.py              (full run)
    python experiments/E6.6/E6_6_window_checker.py --smoke      (pipeline check, on development arrays)

Outputs per run: results/E6.6/<runstamp>/{config.json, codes.csv, windows.csv, registers.csv, area.json,
rtl/, synth/, records/windows.npz}, logs/E6.6/E6.6_<runstamp>.log.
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
from E14_config import E14Config  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E15_config import FAULTS as FAULTS15, E15Config  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import MAIN, OFFSETS as OFFSETS4, RULES as RULES151, SPREADS, E151Config  # noqa: E402
import E15_1_group_spread as e151  # noqa: E402
from E6_6_config import E6_1_CONTROL, FAULTS, GE_UM2, LIBERTY, LIMITS, SELF_TEST, VARIANTS, E66Config  # noqa: E402

EXP = "E6.6"
FI = [FAULTS15.index(f) for f in FAULTS]
REGISTERS = ("a", "b", "S", "Q", "lim_s", "lim_q", "n", "report", "r1", "amp1", "p1", "p2", "z", "g1", "g2", "g3", "v1", "v2", "v3",
             "hit", "valid", "g_out")                                         # the order of tb_registers.v


# ---------------------------------------------------------------------------
# integer model
# ---------------------------------------------------------------------------

def float_limits():
    with open(ROOT / LIMITS, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if (r["read"], r["offset"], r["spread"]) == ("state", "p1", "shrunk"):
                return float(r["running_sum"]), float(r["sum_of_squares"])
    raise ValueError(LIMITS)


def int_limits(L, e):
    return int(L[0] * e.window * 2 ** e.fz), int(L[1] * e.window * 4 ** e.fz)


def design(s, P, p_codes, e):
    """Registers a and b of every group from its spread s and probe residual P (units: step / 16)."""
    f = 2.0 ** (e.fa + e.fz)
    a = np.minimum(np.rint(f / s), 2 ** e.wp - 1).astype(np.int64)
    b = np.rint(f / s * P / (p_codes.sum() / 128.0)).astype(np.int64)
    return a, b


def windows(N, amp, a, b, lim, e):
    """Whether a window statistic is past its limit, per inference (n x M), for residuals N, mean input
    codes amp and registers a, b; with the largest magnitudes of the statistics before saturation."""
    d = N * a[None] - amp[:, None] * b[None]
    top = 2 ** (e.wz - 1) - 1
    z = np.clip((d + 2 ** (e.fa - 1)) >> e.fa, -top, top).reshape(-1, e.window, N.shape[1])
    S, Q = np.zeros_like(z), np.minimum(np.cumsum(z * z, axis=1), 2 ** e.wq - 1)
    acc, cap = np.zeros((len(z), N.shape[1]), np.int64), 2 ** (e.ws - 1) - 1
    for i in range(e.window):
        acc = np.clip(acc + z[:, i], -cap, cap)
        S[:, i] = acc
    return ((np.abs(S) > lim[0]) | (Q > lim[1])).reshape(N.shape)


def self_test_residuals(a, b, p_codes, L, e):
    """Residuals of the self-test (windows x inferences x groups), from the registers a and b that were
    written, and the mean input code of every window."""
    amp0 = (int(p_codes.sum()) + 64) >> 7
    out, amps = [], []
    for kind, share, sign, _ in SELF_TEST:
        amp = amp0 if kind == "mean" else 2 ** e.wa - 1 - amp0
        amps.append(amp)
        z = share * sign * (L[0] if kind == "mean" else math.sqrt(L[1])) * 2.0 ** (e.fa + e.fz)
        alt = np.ones(e.window) if kind == "mean" else 1.0 - 2.0 * (np.arange(e.window) % 2)
        out.append(np.rint((alt[:, None] * z + amp * b[None]) / a[None]))
    lim = 2 ** (e.bd + e.logm) - 1
    return np.clip(np.array(out), -lim, lim).astype(np.int64), amps


# ---------------------------------------------------------------------------
# arrays of E15.1
# ---------------------------------------------------------------------------

def array_streams(prep, bi, d, e, e151c, e15, e14, ages, all_groups=None):
    """Per age: spread, probe residual, codes, integer residuals of the healthy groups and of the group
    with each fault, statistics of the float rule. all_groups: a converter fault for every group."""
    X = {k_: prep[f"{k_}{bi}"][d] for k_ in ("Xl", "Xe")}
    Xl, Xe = X["Xl"] / 255.0, X["Xe"] / 255.0
    A = e151.Array(prep[f"W{bi}"].astype(np.float64), Xl[:e15.n_learn], MODELS[e14.model], e15, e14, E9Config(),
                   np.random.SeedSequence([e151c.seed_base, 1, bi, d]))
    fp = e15m.fault_plan(1, bi, d, A.R, A.K, A.m, e151c)
    unit, oi = A.q / 16.0, OFFSETS4.index("p1")
    p_codes = np.rint(A.p * 255.0).astype(np.int64)
    for t in ages:
        k = A.renew(max(t / 2.0, 1.0), Xl[:e15.n_learn], Xl[e15.n_learn:], False)
        S = A.read(t)
        c, s, cd, ck, z = A.healthy(Xe, S, False)
        fc, fs, _ = A.faulty(Xe, S, False, z, cd, ck, fp)
        sp = e151.spreads(k["ms"])[SPREADS.index("shrunk"), oi]
        g = fp["g"]
        uf = np.concatenate([A.statistics(Xe, c, s, k, slice(None))[1] / sp,
                             A.statistics(Xe, fc[:, FI], fs[:, FI], k, slice(g, g + 1))[1] / sp[g]], axis=1)
        N = np.rint((c - s) / unit).astype(np.int64)
        Nf = np.rint((fc - fs)[:, FI] / unit).astype(np.int64)
        extra = None
        if all_groups:
            b, v = map(int, all_groups.split("_")[1:])
            j = np.arange(A.K) * A.m + fp["j1"]
            extra = N - (e141.stuck_code(cd[:, j], b, v) - cd[:, j])
        yield {"t": t, "s": sp / unit, "P": k["P"] / unit, "p": p_codes, "amp": (X["Xe"].astype(np.int64).sum(axis=1) + 64) >> 7, "g": g, "cd": cd,
               "ck": ck, "x": X["Xe"], "N": N, "Nf": Nf, "float": uf, "every": extra, "j1": fp["j1"]}


def worker(arg):
    bi, e, e151c, e15, e14, prep_path = arg
    prep, L = np.load(prep_path), float_limits()
    lim, rows, out = int_limits(L, e), [], []
    for d in range(e.draws):
        for r in array_streams(prep, bi, d, e, e151c, e15, e14, e.t):
            a, b = design(r["s"], r["P"], r["p"], e)
            pick = np.r_[np.arange(len(a)), np.full(len(FAULTS), r["g"])]
            hit = windows(np.concatenate([r["N"], r["Nf"]], axis=1), r["amp"], a[pick], b[pick], lim, e)
            rep = hit.reshape(-1, e.window, len(pick)).any(axis=1)
            x, y = e15m.window_mr(r["float"], e.window)
            ref = np.maximum(x / L[0], np.sqrt(y / L[1])).astype(np.float32) >= 1.0
            R, amps = self_test_residuals(a, b, r["p"], L, e)
            ok = np.stack([windows(R[i], np.full(e.window, amps[i]), a, b, lim, e).any(axis=0) == SELF_TEST[i][3] for i in range(len(SELF_TEST))])
            out.append((rep, ref, ok))
            rows.append({"block": bi, "draw": d, "t_rel": r["t"], "spread_min": float(r["s"].min()), "spread_max": float(r["s"].max()),
                         "a_max": int(a.max()), "b_abs_max": int(np.abs(b).max()), "amp_max": int(r["amp"].max()), "r_abs_max": int(np.abs(r["N"]).max()),
                         "self_test_passed": int(ok.all())})
    shape = (e.draws, len(e.t))
    return (bi,) + tuple(np.stack([o[i] for o in out]).reshape(shape + out[0][i].shape) for i in range(3)) + (rows,)


# ---------------------------------------------------------------------------
# vectors for the RTL
# ---------------------------------------------------------------------------

def h(v, w):
    return int(v) & ((1 << w) - 1)


def rtl_vectors(cases, prep, e, e151c, e15, e14, rdir):
    n, M = e.rtl_inferences, 1 << e.logm
    L = float_limits()
    lim = int_limits(L, e)
    fc, fx, fv, hits = [], [], [], 0
    for ci, (bi, d) in enumerate(cases):
        r = [r for r in array_streams(prep, bi, d, e, e151c, e15, e14, [t for t in e.t if t <= e.rtl_t])][-1]
        cd, ck, g = r["cd"][:n].astype(np.int64), r["ck"][:n].astype(np.int64), r["g"]
        N = r["N"][:n].copy()
        if ci % 2 == 1:                                                       # bit 5 of a converter stuck at 1
            j = g * M + r["j1"]
            cd[:, j] = e141.stuck_code(cd[:, j], 5, 1)
            N[:, g] = 4 * ck[:, g] - cd[:, g * M:(g + 1) * M].sum(axis=1)
        a, b = design(r["s"], r["P"], r["p"], e)
        hit = windows(N, r["amp"][:n], a, b, lim, e)
        hits += int(hit.sum())
        rep = np.zeros_like(hit)
        for w in range(0, n, e.window):
            rep[w:w + e.window] = np.logical_or.accumulate(hit[w:w + e.window], axis=0)
        K = ck.shape[1]
        fc += [f"{h(a[k], e.wp) << e.wb | h(b[k], e.wb):x}" for k in range(K)] + [f"{lim[0] << e.wq | lim[1]:x}"]
        for i in range(n):
            for k0 in range(0, 128, 8):
                fx.append(f"{sum(int(r['x'][i, k0 + j]) << (8 * j) for j in range(8)):x}")
            for k in range(K):
                y = sum(h(cd[i, k * M + j], e.bd) << (e.bd * j) for j in range(M))
                fv.append(f"{((int(rep[i, k]) << 1 | int(hit[i, k])) << e.bc | h(ck[i, k], e.bc)) << (M * e.bd) | y:x}")
    for name, v in (("coef.hex", fc), ("x.hex", fx), ("vec.hex", fv)):
        (rdir / name).write_text("\n".join(v) + "\n", encoding="utf-8")
    return hits


def register_vectors(case, prep, e, e151c, e15, e14, rdir):
    bi, d = case
    r = [r for r in array_streams(prep, bi, d, e, e151c, e15, e14, [t for t in e.t if t <= e.rtl_t], "adc_6_1")][-1]
    L, n = float_limits(), e.stuck_inferences
    lim, (a, b) = int_limits(L, e), design(r["s"], r["P"], r["p"], e)
    R, amps = self_test_residuals(a, b, r["p"], L, e)
    put = lambda name, v, w: (rdir / name).write_text("\n".join(f"{h(x, w):x}" for x in np.asarray(v).ravel()) + "\n", encoding="utf-8")  # noqa: E731
    (rdir / "coef.hex").write_text("\n".join([f"{h(a[k], e.wp) << e.wb | h(b[k], e.wb):x}" for k in range(len(a))] + [f"{lim[0] << e.wq | lim[1]:x}"]) + "\n",
                                   encoding="utf-8")
    put("selftest.hex", R, 13)
    put("expect.hex", [255 * int(x[3]) for x in SELF_TEST], 8)
    put("amp.hex", np.r_[amps, r["amp"][:n]], 8)
    put("ok.hex", r["N"][:n], 13)
    put("bad.hex", r["every"][:n], 13)
    return [windows(x[:n], r["amp"][:n], a, b, lim, e).any(axis=0) for x in (r["N"], r["every"])]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E6.6")
    args = ap.parse_args()
    e, e151c, e15, e14 = E66Config(), E151Config(), E15Config(), E14Config()
    if args.smoke:
        e15 = dataclasses.replace(e15, seed_base=20261249, eval_runs=(2, 1000))
        e151c, e14 = dataclasses.replace(e151c, seed_base=20261247), dataclasses.replace(e14, blocks_per_layer=1)
        e = dataclasses.replace(e, n_boot=200, rtl_cases=2, rtl_inferences=200, draws=2)
    files = ("rtl/E6.6/window_checker.v", "rtl/E6.6/bit_monitor.v", "rtl/E6.5/input_sum.v", "tb/E6.6/tb_window_checker.v", "tb/E6.6/tb_registers.v",
             "tb/E6.6/tb_bit_monitor.v", "rtl/E6/drift_checker.v", "rtl/E6/pwl_band.v", "rtl/E6/checker_top.v", "rtl/E6/pwl_case.vh")
    inputs = [ROOT / "experiments" / n for n in (
        "E6.6/E6_6_window_checker.py", "E6.6/E6_6_config.py", "E6.6/E6_6_protocol.md", "E6.6/independent/e66_check.py",
        "E15.1/E15_1_group_spread.py", "E15.1/E15_1_config.py", "E15/E15_rule_design.py", "E15/E15_config.py",
        "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py", "E14/E14_workload.py", "E14/E14_config.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py")] + [ROOT / n for n in files] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")] + [ROOT / LIMITS]
    h0 = net14.file_hashes(inputs)
    if None in h0.values() and not args.smoke:
        print("E6.6: inputs missing: " + ", ".join(k_ for k_, v in h0.items() if v is None), file=sys.stderr)
        return 1
    paths = io_utils.resolve_paths(args.out, exp=EXP, suffix="_smoke" if args.smoke else "")
    run_dir, stamp = paths.run_dir, paths.runstamp
    log = io_utils.get_logger(EXP, paths.logs / f"{EXP}_{stamp}.log")
    log.info("%s run %s starting (smoke=%s)", EXP, stamp, args.smoke)
    plan = json.loads(json.dumps({"e6_6": dataclasses.asdict(e), "e15_1": dataclasses.asdict(e151c), "e15": dataclasses.asdict(e15),
                                  "e14": dataclasses.asdict(e14), "faults": FAULTS, "variants": VARIANTS, "self_test": SELF_TEST, "limits": LIMITS,
                                  "smoke": args.smoke}))
    snap = io_utils.config_snapshot(e, vars(args), {"runstamp": stamp, "plan": plan, "pcm_drift_version": pcm_drift.__version__,
                                                    "input_sha256": h0})
    for k_ in ("python", "numpy", "platform"):
        snap.pop(k_, None)
    io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    for sub in ("records", "rtl", "registers", "synth", "partial"):
        (run_dir / sub).mkdir(exist_ok=True)
    src = (ROOT / LIMITS).parent
    prep_path = src / "partial" / "prep_fresh.npz"
    if args.smoke or not prep_path.exists():
        prep_path = run_dir / "partial" / "prep.npz"
        arrs, _ = e15m.prepare(0, e15, e14) if args.smoke else e151.prepare(e151c, e14, e15)
        np.savez(prep_path, **arrs)
        log.info("inputs computed again")
    prep = np.load(prep_path)
    nb = sum(1 for k_ in prep.files if k_.startswith("W"))
    # B: integer model on every array
    res, rows = {}, []
    with mp.get_context("fork").Pool(e.workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(worker, [(b, e, e151c, e15, e14, str(prep_path)) for b in range(nb)]):
            res[r[0]] = r[1:4]
            rows += r[4]
    rows.sort(key=lambda r: (r["block"], r["draw"], r["t_rel"]))
    net14.write_csv(run_dir / "codes.csv", rows)
    np.savez_compressed(run_dir / "records" / "windows.npz", **{f"{n}_{b}": v for b in range(nb) for n, v in zip(("model", "float", "self_test"), res[b])})
    mx = {k_: max(r[k_] for r in rows) for k_ in ("a_max", "b_abs_max", "amp_max", "r_abs_max", "spread_max")}
    mx["spread_min"] = min(r["spread_min"] for r in rows)
    L = float_limits()
    lim = int_limits(L, e)
    fits = mx["a_max"] < 2 ** e.wp - 1 and mx["b_abs_max"] < 2 ** (e.wb - 1) and mx["amp_max"] < 2 ** e.wa and mx["r_abs_max"] < 2 ** (e.bd + e.logm) \
        and lim[0] < 2 ** (e.ws - 1) - 1 and lim[1] < 2 ** e.wq - 1
    log.info("B: largest codes %s, limits %s; every one fits its width: %s", {k_: round(v, 2) for k_, v in mx.items()}, lim, fits)
    log.info("B: self-test passed by %d of %d groups in every window", sum(int(res[b][2].all(axis=2).sum()) for b in range(nb)),
             sum(res[b][2].all(axis=2).size for b in range(nb)))
    if not args.smoke and (src / "records" / "fresh_0.npz").exists():
        ui = [r[0] for r in RULES151].index(MAIN)
        ti = [e151c.t.index(t) for t in e.t]
        bad = tot = 0
        for b in range(nb):
            Z = np.load(src / "records" / f"fresh_{b}.npz")
            K = Z["healthy"].shape[-1]
            ref = np.concatenate([Z["healthy"][0, ui][ti][:, :e.draws], Z["faulty"][0, ui][ti][:, :e.draws][..., FI]], axis=-1) >= 1.0
            mine = np.moveaxis(res[b][1], 0, 1)
            tot, bad = tot + ref.size, bad + int((ref != mine).sum())
            assert K + len(FAULTS) == mine.shape[-1]
        log.info("R0a: the float rule equals E15.1's records: %d windows, %d differ", tot, bad)
    bt = e15m.Boot(nb, dataclasses.replace(e15, seed_base=e.seed, n_boot=e.n_boot, level=e.level))

    def mean(v):
        """Mean over the blocks of their shares of true entries, from whole numbers, so that equal replicates stay equal."""
        den = math.lcm(*[x.size for x in v])
        return np.array([int(x.sum()) * (den // x.size) for x in v]), bt.W.sum(axis=1) * den

    rows_w, g2 = [], 0.0
    for i, t in enumerate(e.t):
        for name in ("no fault",) + FAULTS:
            c = slice(None, -len(FAULTS)) if name == "no fault" else FAULTS.index(name) - len(FAULTS)
            (m_, n_), (f_, _) = (mean([res[b][j][:, i][..., c] for b in range(nb)]) for j in (0, 1))
            a, b_, d_ = (bt.ci(bt.W @ x / n_) for x in (m_, f_, m_ - f_))
            rows_w.append({"t_rel": t, "fault": name, "checker": a[0], "checker_lo": a[1], "checker_hi": a[2], "float": b_[0],
                           "difference": d_[0], "difference_lo": d_[1], "difference_hi": d_[2]})
            if name == "no fault":
                g2 = max(g2, abs(d_[0]))
            log.info("B t/t0 %g, %s: windows reported %.5f, float rule %.5f (difference %+.5f, %+.5f to %+.5f)", t, name, a[0], b_[0], *d_)
    net14.write_csv(run_dir / "windows.csv", rows_w)

    def tool(argv, cwd=ROOT):
        return subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True)

    # F: RTL against the integer model;  R: stuck register bits
    g1 = None
    wide = [b for b in range(nb) if prep[f"W{b}"].shape[1] == 128]
    pick = [(wide[(i * len(wide)) // e.rtl_cases], i % e.draws) for i in range(e.rtl_cases)]
    n_hit = rtl_vectors(pick, prep, e, e151c, e15, e14, run_dir / "rtl")
    want = register_vectors((wide[len(wide) // 2], 0), prep, e, e151c, e15, e14, run_dir / "registers")
    if shutil.which("iverilog"):
        cc = tool(["iverilog", "-g2012", "-o", str(run_dir / "rtl" / "sim"), f"-DNCASE={len(pick)}", f"-DNINF={e.rtl_inferences}"]
                  + [str(ROOT / n) for n in ("tb/E6.6/tb_window_checker.v", "rtl/E6.6/window_checker.v", "rtl/E6.5/input_sum.v")])
        if cc.returncode != 0:
            raise RuntimeError(f"iverilog: {cc.stderr[-800:]}")
        rs = tool(["vvp", "sim"], cwd=run_dir / "rtl")
        out = re.sub(r"^\S*/(tb/)", r"\1", rs.stdout + rs.stderr, flags=re.M)
        (run_dir / "rtl" / "sim.txt").write_text(out, encoding="utf-8")
        (run_dir / "rtl" / "sim").unlink(missing_ok=True)
        mr = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", out)
        g1 = (int(mr.group(1)), int(mr.group(2))) if mr else None
        log.info("F: RTL against the integer model, arrays %s at t/t0 %g: %s (%d inferences past a limit)", pick, e.rtl_t,
                 f"{g1[0]} mismatches of {g1[1]} vectors" if g1 else "no result line", n_hit)
        cc = tool(["iverilog", "-g2012", "-o", str(run_dir / "rtl" / "sim")] + [str(ROOT / n) for n in ("tb/E6.6/tb_bit_monitor.v", "rtl/E6.6/bit_monitor.v")])
        if cc.returncode != 0:
            raise RuntimeError(f"iverilog: {cc.stderr[-800:]}")
        rs = tool(["vvp", "sim"], cwd=run_dir / "rtl")
        (run_dir / "rtl" / "monitor.txt").write_text(re.sub(r"^\S*/(tb/)", r"\1", rs.stdout + rs.stderr, flags=re.M), encoding="utf-8")
        (run_dir / "rtl" / "sim").unlink(missing_ok=True)
        mr = re.search(r"RESULT (\d+) mismatches of (\d+) windows", rs.stdout)
        log.info("F: monitor of the converter bits against its behavioural model: %s", mr.group(0)[7:] if mr else "no result line")
        g1 = (g1[0] + int(mr.group(1)), g1[1]) if g1 and mr else None
        cc = tool(["iverilog", "-g2012", "-o", str(run_dir / "registers" / "sim"), f"-DNTEST={len(SELF_TEST)}", f"-DNSTR={e.stuck_inferences}"]
                  + [str(ROOT / n) for n in ("tb/E6.6/tb_registers.v", "rtl/E6.6/window_checker.v")])
        if cc.returncode != 0:
            raise RuntimeError(f"iverilog: {cc.stderr[-800:]}")
        tool(["vvp", "sim"], cwd=run_dir / "registers")
        (run_dir / "registers" / "sim").unlink(missing_ok=True)
        lines = [x.split() for x in (run_dir / "registers" / "registers.txt").read_text(encoding="utf-8").splitlines()]
        good = lines[0]
        bits = lambda v: "".join("1" if x else "0" for x in v[::-1])  # noqa: E731
        log.info("R: without a fault the self-test passes and the reports equal the integer model: %s",
                 good[4] == "1" and good[5] == bits(want[0]) and good[6] == bits(want[1]))
        reg = {n: {"register": n, "bits": 0, "faults": 0, "miss": 0, "false": 0, "harmful": 0, "found": 0, "harmful_not_found": 0} for n in REGISTERS}
        for x in lines[1:]:
            r = reg[REGISTERS[int(x[0])]]
            miss = any(g_ == "1" and y != "1" for g_, y in zip(good[6], x[6]))
            false = any(g_ == "0" and y != "0" for g_, y in zip(good[5], x[5]))
            r["bits"] += int(x[3]) == 0
            r["faults"] += 1
            r["miss"] += miss
            r["false"] += false
            r["harmful"] += miss or false
            r["found"] += x[4] != "1"
            r["harmful_not_found"] += (miss or false) and x[4] == "1"
        tot = {"register": "all", **{k_: sum(r[k_] for r in reg.values()) for k_ in list(next(iter(reg.values())))[1:]}}
        net14.write_csv(run_dir / "registers.csv", list(reg.values()) + [tot])
        log.info("R: %d register bits, %d stuck-at faults: %d suppress a report, %d cause a false one, %d of these %d harmful ones are found by the "
                 "self-test, which finds %d in all", tot["bits"], tot["faults"], tot["miss"], tot["false"], tot["harmful"] - tot["harmful_not_found"],
                 tot["harmful"], tot["found"])
    else:
        log.info("F, R: not run (iverilog not found)")

    # S: synthesis, timing, power
    area, sdir = {}, run_dir / "synth"
    for tag, top, vfiles, params in VARIANTS:
        if not shutil.which("yosys"):
            log.info("S %s: not run (yosys not found)", tag)
            continue
        out_v = (sdir / f"{tag}.v").relative_to(ROOT)
        (sdir / f"{tag}.ys").write_text("\n".join(
            ["read_verilog -sv " + " ".join(f"rtl/{f}" for f in vfiles)]
            + ([f"chparam {' '.join(f'-set {k_} {v}' for k_, v in params)} {top}"] if params else [])
            + [f"hierarchy -top {top}", f"synth -top {top}", f"dfflibmap -liberty {LIBERTY}", f"abc -liberty {LIBERTY}", "opt_clean",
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
    log.info("G2 (windows without a fault reported within %.4f of the float rule at every age): %s (largest %.5f)", e.g2_rate, g2 <= e.g2_rate, g2)
    log.info("G3 (setup met at %.0f ns): %s", e.clock_ns, all(v.get("worst_slack_ns", -1.0) >= 0.0 for v in area.values()) if area else "not run")
    log.info("%s run %s finished (%.0f s)", EXP, stamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
