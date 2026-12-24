#!/usr/bin/env python3
"""E6.7: the rule of E17 in hardware: E6.6's checker with a sum of squares wide enough for the limits of every stage
of the network and with a limit on a single inference, against the float rule on E17's arrays; faults in its registers,
self-test, area, timing and power.

Run from the project root:

    python experiments/E6.7/E6_7_stage_checker.py              (full run)
    python experiments/E6.7/E6_7_stage_checker.py --smoke      (pipeline check, on a smoke run of E17)

Needs the run of E17 with its files in partial/. Outputs per run: results/E6.7/<runstamp>/{config.json, codes.csv,
windows.csv, registers.csv, area.json, rtl/, registers/, synth/, records/windows.npz}, logs/E6.7/E6.7_<runstamp>.log.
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
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, start  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E17_config import ARMS, MAIN, MAIN_ARM, RULES, STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E6_6_window_checker import design, h  # noqa: E402
from E6_7_config import E17_RUN, E6_1_CONTROL, FAULTS, GE_UM2, LIBERTY, SELF_TEST, VARIANTS, E67Config  # noqa: E402

EXP = "E6.7"
AI, UI = [a[0] for a in ARMS].index(MAIN_ARM), [r[0] for r in RULES].index(MAIN)
OI, CORR = e17.OI[UI], ARMS[AI][2]
REGISTERS = ("a", "b", "S", "Q", "lim_s", "lim_q", "n", "report", "r1", "amp1", "p1", "p2", "z", "g1", "g2", "g3", "v1", "v2", "v3",
             "hit", "valid", "g_out", "lim_z", "g4", "v4", "first", "big")                                # the order of tb_registers.v
_D = None


# ---------------------------------------------------------------------------
# integer model
# ---------------------------------------------------------------------------

def float_limits(run17):
    """stage -> E17's limits per stage: running sum, sum of squares, single inference."""
    with open(run17 / "limits.csv", newline="", encoding="utf-8") as fh:
        return {r["stage"]: tuple(float(r[c]) for c in ("running_sum", "sum_of_squares", "one_inference"))
                for r in csv.DictReader(fh) if (r["arm"], r["rule"], r["limits"]) == (MAIN_ARM, MAIN, "stage")}


def int_limits(L, e):
    return int(L[0] * e.window * 2 ** e.fz), int(L[1] * e.window * 4 ** e.fz), int(L[2] * 2 ** e.fz)


def passed(N, amp, a, b, lim, e):
    """Per inference (n x M) whether a window sum and whether |z| is past its limit."""
    top = 2 ** (e.wz - 1) - 1
    z = np.clip((N * a[None] - amp[:, None] * b[None] + 2 ** (e.fa - 1)) >> e.fa, -top, top).reshape(-1, e.window, N.shape[1])
    Q, S = np.minimum(np.cumsum(z * z, axis=1), 2 ** e.wq - 1), np.zeros_like(z)
    acc, cap = np.zeros((len(z), N.shape[1]), np.int64), 2 ** (e.ws - 1) - 1
    for i in range(e.window):
        acc = np.clip(acc + z[:, i], -cap, cap)
        S[:, i] = acc
    return ((np.abs(S) > lim[0]) | (Q > lim[1])).reshape(N.shape), (np.abs(z) > lim[2]).reshape(N.shape)


def self_test_values(kind, share, sign, L, e):
    """The values of z of one window of the self-test, in its units: their sum, the sum of their squares or the one value
    is the share of the limit, spread over the window so that rounding does not add up."""
    n, u = np.arange(1, e.window + 1), 2.0 ** e.fz
    if kind == "mean":
        return sign * np.diff(np.rint(share * L[0] * e.window * u * n / e.window), prepend=0.0)
    if kind == "one":
        return np.rint(sign * share * L[2] * u) * (n == e.window // 2 + 1)
    goal, z, done = share ** 2 * L[1] * u ** 2, np.zeros(e.window), 0.0
    m = math.floor(math.sqrt(goal))
    for i in range(e.window):
        z[i] = m + (done + (m + 1) ** 2 <= goal * (i + 1))
        done += z[i] ** 2
    return z * (1.0 - 2.0 * (np.arange(e.window) % 2))


def self_test_residuals(a, b, p_codes, L, e):
    """Residuals of the self-test (windows x inferences x groups) from the registers as written, and the mean input
    code of every window."""
    amp0 = (int(p_codes.sum()) + 64) >> 7
    out, amps = [], []
    for kind, share, sign, _ in SELF_TEST:
        amps.append(2 ** e.wa - 1 - amp0 if kind == "square" else amp0)
        z = self_test_values(kind, share, sign, L, e)
        out.append(np.rint((z[:, None] * 2.0 ** e.fa + amps[-1] * b[None]) / a[None]))
    lim = 2 ** (e.bd + e.logm) - 1
    return np.clip(np.array(out), -lim, lim).astype(np.int64), amps


# ---------------------------------------------------------------------------
# arrays of E17
# ---------------------------------------------------------------------------

def streams(bi, b, c, ages, e17c, e15, e14, run17, every=None):
    """Per age of the array of tile bi on chip c: spread, probe residual, codes, integer residuals of the healthy groups and
    of the group with each fault, window values of the float rule. every: a converter fault for every group."""
    seed = e17c.seed_base
    Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    Xd, P = np.load(run17 / "partial" / "design.npz")[f"use{bi}"] / 255.0, np.load(run17 / "partial" / f"use_{c}.npz")
    A = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([seed, 1, 1, bi, c]))
    fp = e142m.sites(bi, c, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=seed), dataclasses.replace(E142Config(), seed_base=seed))
    nw = e15.eval_runs[0] * e15.eval_runs[1] // e15.window
    flip = np.arange(nw) * e15.window + np.random.default_rng(np.random.SeedSequence([seed, 5, bi, c])).integers(0, e15.window, nw)
    unit, g = A.q / 16.0, fp["g"]
    for t in ages:
        ti = e17c.t.index(t)
        A.rng = np.random.default_rng(np.random.SeedSequence([seed, 2, 1, bi, c, ti]))
        Xs, x = P[f"store_{ti}_{bi}"] / 255.0, P[f"use_{ti}_{bi}"]
        X = x / 255.0
        k = e17.renewal(A, max(t / 2.0, 1.0), Xs[:e15.n_learn], Xs[e15.n_learn:], CORR)
        q, S = e17.spreads(k, k)[UI], A.read(t)
        cs, s, cd, ck, _ = A.healthy(X, S, False)
        N, u = [np.rint((cs - s) / unit)], [A.statistics(X, cs, s, k, slice(None))[OI] / q]
        for f in FAULTS:
            X_, c1, s1 = A.group(X, S, f, fp, cd, ck, flip)
            N.append(np.rint((c1 - s1) / unit))
            u.append(A.statistics(X_, c1, s1, k, slice(g, g + 1))[OI] / q[g])
        extra = None
        if every:
            bit, v = map(int, every.split("_")[1:])
            j = np.arange(A.K) * A.m + fp["j1"]
            extra = N[0].astype(np.int64) - (e141.stuck_code(cd[:, j], bit, v) - cd[:, j])
        yield {"t": t, "s": q / unit, "P": k["P"] / unit, "p": np.rint(A.p * 255.0).astype(np.int64), "amp": (x.astype(np.int64).sum(axis=1) + 64) >> 7,
               "g": g, "j1": fp["j1"], "cd": cd, "ck": ck, "x": x, "N": np.concatenate(N, axis=1).astype(np.int64),
               "float": e17.three(np.concatenate(u, axis=1), e15.window), "every": extra}


def tile_job(arg):
    bi, b, e, e17c, e15, e14, run17 = arg
    L = float_limits(run17)[b[0].split(".")[0]]
    lim, rows, out = int_limits(L, e), [], []
    for c in range(min(e.chips, e17c.chips)):
        for r in streams(bi, b, c, [t for t in e.t if t in e17c.t], e17c, e15, e14, run17):
            a, b_ = design(r["s"], r["P"], r["p"], e)
            pick = np.r_[np.arange(len(a)), np.full(len(FAULTS), r["g"])]
            two, one = (v.reshape(-1, e.window, len(pick)).any(axis=1) for v in passed(r["N"], r["amp"], a[pick], b_[pick], lim, e))
            v = r["float"]
            ref = (v[..., 0] > L[0]) | (v[..., 1] > L[1])
            R, amps = self_test_residuals(a, b_, r["p"], L, e)
            ok = []
            for i, x in enumerate(SELF_TEST):
                h1, h2 = passed(R[i], np.full(e.window, amps[i]), a, b_, lim, e)
                ok.append((h1 | h2).any(axis=0) == x[3])
            out.append((np.stack([two, two | one]), np.stack([ref, ref | (v[..., 2] > L[2])]), np.array(ok), v.astype(np.float32)))
            rows.append({"tile": bi, "chip": c, "t_rel": r["t"], "spread_min": float(r["s"].min()), "spread_max": float(r["s"].max()), "a_max": int(a.max()),
                         "b_abs_max": int(np.abs(b_).max()), "amp_max": int(r["amp"].max()), "r_abs_max": int(np.abs(r["N"]).max()), "self_test_passed": int(np.all(ok))})
    shape = (-1, len([t for t in e.t if t in e17c.t]))
    return (bi,) + tuple(np.stack([o[i] for o in out]).reshape(shape + out[0][i].shape) for i in range(4)) + (rows,)


# ---------------------------------------------------------------------------
# vectors for the RTL
# ---------------------------------------------------------------------------

def coefficients(a, b, lim, e):
    return [f"{h(a[k], e.wp) << e.wb | h(b[k], e.wb):x}" for k in range(len(a))] + [f"{(lim[2] << (e.ws - 1) | lim[0]) << e.wq | lim[1]:x}"]


def full(v, K=8):
    """The groups of a tile of the first stage twice, so that the checker of 8 groups is busy."""
    return np.concatenate([v] * (K // v.shape[-1]), axis=-1)


def rtl_vectors(cases, blocks, e, e17c, e15, e14, run17, rdir):
    n, M = e.rtl_inferences, 1 << e.logm
    fc, fx, fv, hits = [], [], [], 0
    for ci, (bi, c) in enumerate(cases):
        r = next(streams(bi, blocks[bi], c, [e.rtl_t], e17c, e15, e14, run17))
        lim = int_limits(float_limits(run17)[blocks[bi][0].split(".")[0]], e)
        cd, ck, K = r["cd"][:n].astype(np.int64), r["ck"][:n].astype(np.int64), r["ck"].shape[1]
        N = r["N"][:n, :K].copy()
        if ci % 2 == 1:                                                       # bit 5 of a converter stuck at 1
            j = r["g"] * M + r["j1"]
            cd[:, j] = e141.stuck_code(cd[:, j], 5, 1)
            N[:, r["g"]] = 4 * ck[:, r["g"]] - cd[:, r["g"] * M:(r["g"] + 1) * M].sum(axis=1)
        a, b = design(r["s"], r["P"], r["p"], e)
        h1, h2 = passed(N, r["amp"][:n], a, b, lim, e)
        hit = h1 | h2
        a, b, N, hit, ck, cd = full(a), full(b), full(N), full(hit), full(ck), full(cd, 8 * M)
        hits += int(hit.sum())
        rep = np.zeros_like(hit)
        for w in range(0, n, e.window):
            rep[w:w + e.window] = np.logical_or.accumulate(hit[w:w + e.window], axis=0)
        fc += coefficients(a, b, lim, e)
        for i in range(n):
            for k0 in range(0, 128, 8):
                fx.append(f"{sum(int(r['x'][i, k0 + j]) << (8 * j) for j in range(8)):x}")
            for k in range(8):
                y = sum(h(cd[i, k * M + j], e.bd) << (e.bd * j) for j in range(M))
                fv.append(f"{((int(rep[i, k]) << 1 | int(hit[i, k])) << e.bc | h(ck[i, k], e.bc)) << (M * e.bd) | y:x}")
    for name, v in (("coef.hex", fc), ("x.hex", fx), ("vec.hex", fv)):
        (rdir / name).write_text("\n".join(v) + "\n", encoding="utf-8")
    return hits


def register_vectors(case, blocks, e, e17c, e15, e14, run17, rdir):
    bi, c = case
    r = next(streams(bi, blocks[bi], c, [e.rtl_t], e17c, e15, e14, run17, "adc_6_1"))
    L, n, K = float_limits(run17)[blocks[bi][0].split(".")[0]], e.stuck_inferences, r["ck"].shape[1]
    lim, (a, b) = int_limits(L, e), design(r["s"], r["P"], r["p"], e)
    R, amps = self_test_residuals(a, b, r["p"], L, e)
    put = lambda name, v, w: (rdir / name).write_text("\n".join(f"{h(x, w):x}" for x in np.asarray(v).ravel()) + "\n", encoding="utf-8")  # noqa: E731
    (rdir / "coef.hex").write_text("\n".join(coefficients(full(a), full(b), lim, e)) + "\n", encoding="utf-8")
    put("selftest.hex", full(R), 13)
    put("expect.hex", [255 * int(x[3]) for x in SELF_TEST], 8)
    put("amp.hex", np.r_[amps, r["amp"][:n]], 8)
    put("ok.hex", full(r["N"][:n, :K]), 13)
    put("bad.hex", full(r["every"][:n]), 13)
    return [full(np.logical_or(*passed(x[:n], r["amp"][:n], a, b, lim, e)).any(axis=0)) for x in (r["N"][:, :K], r["every"])]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def tool(argv, cwd=ROOT):
    return subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True)


def simulate(top, files, defs, cwd):
    cc = tool(["iverilog", "-g2012", "-o", str(cwd / "sim"), *defs, *[str(ROOT / f) for f in files]])
    if cc.returncode != 0:
        raise RuntimeError(f"iverilog {top}: {cc.stderr[-800:]}")
    rs = tool(["vvp", "sim"], cwd=cwd)
    (cwd / "sim").unlink(missing_ok=True)
    return re.sub(r"^\S*/(tb/)", r"\1", rs.stdout + rs.stderr, flags=re.M)


def registers(run_dir, want, log):
    lines = [x.split() for x in (run_dir / "registers" / "registers.txt").read_text(encoding="utf-8").splitlines()]
    good, bits = lines[0], lambda v: "".join("1" if x else "0" for x in v[::-1])
    log.info("R: without a fault the self-test passes and the reports equal the integer model: %s",
             good[4] == "1" and good[5] == bits(want[0]) and good[6] == bits(want[1]))
    reg = {n: {"register": n, "bits": 0, "faults": 0, "miss": 0, "false": 0, "harmful": 0, "found": 0, "harmful_not_found": 0} for n in REGISTERS}
    for x in lines[1:]:
        r = reg[REGISTERS[int(x[0])]]
        miss, false = any(g == "1" and y != "1" for g, y in zip(good[6], x[6])), any(g == "0" and y != "0" for g, y in zip(good[5], x[5]))
        for k, v in (("bits", int(x[3]) == 0), ("faults", 1), ("miss", miss), ("false", false), ("harmful", miss or false), ("found", x[4] != "1"),
                     ("harmful_not_found", (miss or false) and x[4] == "1")):
            r[k] += v
    tot = {"register": "all", **{k: sum(r[k] for r in reg.values()) for k in list(next(iter(reg.values())))[1:]}}
    net14.write_csv(run_dir / "registers.csv", list(reg.values()) + [tot])
    log.info("R: %d register bits, %d stuck-at faults: %d suppress a report, %d cause a false one; %d of these %d are found by the self-test, which finds %d in all",
             tot["bits"], tot["faults"], tot["miss"], tot["false"], tot["harmful"] - tot["harmful_not_found"], tot["harmful"], tot["found"])


def synthesis(run_dir, e, log):
    area, sdir = {}, run_dir / "synth"
    for tag, top, vfiles, params in VARIANTS:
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
        um2 = float(re.findall(r"Chip area for (?:top )?module .*?: ([0-9.]+)", txt)[-1])
        last = txt.split("Printing statistics")[-1].split("=== design hierarchy ===")[0]
        area[tag] = {"parameters": dict(params), "cells": int(re.findall(r"Number of cells:\s+(\d+)", txt)[-1]), "area_um2": um2, "GE": um2 / GE_UM2,
                     "flip_flops": sum(int(x) for x in re.findall(r"sky130_fd_sc_hd__(?:df|dl|edf|sdf)\w+\s+(\d+)", last))}
        (sdir / f"sta_{tag}.tcl").write_text("\n".join([
            f"read_liberty {LIBERTY}", f"read_verilog {out_v}", f"link_design {top}", f"create_clock -name clk -period {e.clock_ns:g} [get_ports clk]",
            "set_input_delay 0 -clock clk [all_inputs]", "set_output_delay 0 -clock clk [all_outputs]", "report_checks -path_delay max -digits 3",
            "report_worst_slack -max -digits 3", f"set_power_activity -input -activity {e.activity:g}", "report_power -digits 4", "exit"]) + "\n",
            encoding="utf-8", newline="\n")
        if shutil.which("sta"):
            rs = tool(["sta", str((sdir / f"sta_{tag}.tcl").relative_to(ROOT))])
            txt = rs.stdout + rs.stderr
            (sdir / f"sta_{tag}.txt").write_text(txt, encoding="utf-8")
            slack = float(re.findall(r"worst slack(?:\s+max)?\s+(-?[0-9.]+)", txt)[-1])
            area[tag].update({"worst_slack_ns": slack, "fmax_mhz": 1000.0 / (e.clock_ns - slack),
                              "power_mw": 1000.0 * float(re.findall(r"^Total\s+\S+\s+\S+\s+\S+\s+(\S+)", txt, flags=re.M)[-1])})
        v = area[tag]
        log.info("S %s: cells %d, area %.4f um2, %.1f GE, flip-flops %d%s", tag, v["cells"], um2, v["GE"], v["flip_flops"],
                 f", worst slack {v['worst_slack_ns']:.3f} ns, Fmax {v['fmax_mhz']:.1f} MHz, power {v['power_mw']:.3f} mW" if "power_mw" in v else "")
    io_utils_save(area, run_dir / "area.json")
    c = area["checker_top_8_4_nsl5"]
    log.info("R0b: control equals E6.1 (%d cells, %.4f um2, slack %.3f ns): %s", *E6_1_CONTROL.values(),
             c["cells"] == E6_1_CONTROL["cells"] and abs(c["area_um2"] - E6_1_CONTROL["area_um2"]) < 0.01
             and abs(c.get("worst_slack_ns", E6_1_CONTROL["slack_ns"]) - E6_1_CONTROL["slack_ns"]) < 0.001)
    return area


def io_utils_save(d, path):
    path.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/")
    ap.add_argument("--out", default="results/E6.7")
    args = ap.parse_args()
    args.resume = None
    e, run17 = E67Config(), (ROOT / args.e17).resolve()
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e = dataclasses.replace(e, n_boot=200, rtl_inferences=200, chips=1)
    files = ("rtl/E6.7/window_checker.v", "rtl/E6.5/input_sum.v", "tb/E6.7/tb_window_checker.v", "tb/E6.7/tb_registers.v", "rtl/E6/drift_checker.v",
             "rtl/E6/pwl_band.v", "rtl/E6/checker_top.v", "rtl/E6/pwl_case.vh")
    h0 = net14.file_hashes(base_inputs(("E6.7/E6_7_stage_checker.py", "E6.7/E6_7_config.py", "E6.7/E6_7_protocol.md", "E6.7/independent/e67_check.py",
                                        "E6.6/E6_6_window_checker.py", "E6.6/E6_6_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py"))
                           + [ROOT / n for n in files] + [run17 / "limits.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E6.7: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e6_7": dataclasses.asdict(e), "e17_run": run17.name, "faults": FAULTS, "variants": VARIANTS, "self_test": SELF_TEST, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{e.chips} chips, {len(FAULTS)} faults")
    t0 = time.perf_counter()
    for sub in ("records", "rtl", "registers", "synth"):
        (run_dir / sub).mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    blocks, _D = J["blocks"]["use"], e17.Design(e17c, e14, e15)
    stage, nb = np.array([b[0].split(".")[0] for b in blocks]), len(blocks)
    # B: integer model on every array
    res, rows = {}, []
    with mp.get_context("fork").Pool(e.workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(tile_job, [(i, b, e, e17c, e15, e14, run17) for i, b in enumerate(blocks)]):
            res[r[0]] = r[1:5]
            rows += r[5]
    rows.sort(key=lambda r: (r["tile"], r["chip"], r["t_rel"]))
    net14.write_csv(run_dir / "codes.csv", rows)
    np.savez_compressed(run_dir / "records" / "windows.npz", **{f"{n}_{b}": v for b in range(nb) for n, v in zip(("model", "float", "self_test"), res[b])})
    mx, LF = {k_: max(r[k_] for r in rows) for k_ in ("a_max", "b_abs_max", "amp_max", "r_abs_max", "spread_max")}, float_limits(run17)
    mx["spread_min"], lims = min(r["spread_min"] for r in rows), {s: int_limits(v, e) for s, v in LF.items()}
    fits = mx["a_max"] < 2 ** e.wp - 1 and mx["b_abs_max"] < 2 ** (e.wb - 1) and mx["amp_max"] < 2 ** e.wa and mx["r_abs_max"] < 2 ** (e.bd + e.logm) \
        and all(v[0] < 2 ** (e.ws - 1) - 1 and v[1] < 2 ** e.wq - 1 and v[2] < 2 ** (e.wz - 1) - 1 for v in lims.values())
    log.info("B: largest codes %s, limits %s; every one fits its width: %s", {k_: round(v, 2) for k_, v in mx.items()}, lims, fits)
    log.info("B: self-test passed by %d of %d groups in every window", sum(int(res[b][2].all(axis=2).sum()) for b in range(nb)), sum(res[b][2].all(axis=2).size for b in range(nb)))
    ages, tot, bad = [t for t in e.t if t in e17c.t], 0, 0
    for b in range(nb):                                                       # window values of the float rule against E17's records
        Z, mine = np.load(run17 / "records" / f"ev_{b}.npz"), res[b][3]
        for ti, t in enumerate(ages):
            k17, K, nc = e17c.t.index(t), mine.shape[3] - len(FAULTS), len(mine)
            old = np.concatenate([Z["healthy"][AI, UI, k17, :nc], Z["faulty"][list(e17.FAULT_RULES).index(MAIN), k17, :nc][:, :, [e17.FAULTS.index(f) for f in FAULTS]]], axis=2)
            tot, bad = tot + old.size, bad + int((np.abs(mine[:, ti] - old) > 2e-3 * np.maximum(np.abs(old), 1e-2)).sum())
            assert K == Z["healthy"].shape[5]
    log.info("R0a: window values of the float rule equal E17's records within their rounding: %d values, %d differ", tot, bad)
    W, rows_w, g2 = e17.resamples(stage, e.n_boot, [e.seed, 11]), [], 0.0
    layer, ck = [b[0] for b in blocks], np.array([J["checks"][s] for s in STAGES if s in set(stage)], float)
    tw = np.array([J["tiles"][n] / layer.count(n) for n in layer])
    stages = [s for s in STAGES if s in set(stage)]
    for ti, t in enumerate(ages):
        for li, what in enumerate(("window sums", "with one inference")):
            for name in ("no fault",) + FAULTS:
                sel = slice(None, -len(FAULTS)) if name == "no fault" else FAULTS.index(name) - len(FAULTS)
                m, f = (np.array([res[b][j][:, ti, li][..., sel].mean() for b in range(nb)]) for j in (0, 1))
                if name == "no fault":                                        # over the network, stages weighted by their group checks
                    v = [np.stack([(W * x)[:, stage == s].sum(axis=1) / W[:, stage == s].sum(axis=1) for s in stages], axis=1) @ (ck / ck.sum()) for x in (m, f)]
                else:
                    v = [(W @ (tw * x)) / (W @ tw) for x in (m, f)]
                a, b_, d = (e17.interval(x, e.level) for x in (*v, v[0] - v[1]))
                per = {f"difference_{s}": float((m - f)[stage == s].mean()) for s in stages}
                rows_w.append({"t_rel": t, "limits": what, "fault": name, "checker": a[0], "checker_lo": a[1], "checker_hi": a[2], "float": b_[0],
                               "difference": d[0], "difference_lo": d[1], "difference_hi": d[2], **per})
                if name == "no fault":
                    g2 = max(g2, abs(d[0]))
                log.info("B t/t0 %g, %s, %s: windows reported %.5f, float rule %.5f (difference %+.5f, %+.5f to %+.5f)", t, what, name, a[0], b_[0], *d)
    net14.write_csv(run_dir / "windows.csv", rows_w)
    # F: RTL against the integer model;  R: stuck register bits in an array of the first and one of the last stage
    ids = {s: np.nonzero(stage == s)[0] for s in stages}
    pick = [(int(ids[stages[i % len(stages)]][(i // len(stages)) * 3 % len(ids[stages[i % len(stages)]])]), (i // len(stages)) % min(e.chips, e17c.chips)) for i in range(e.rtl_cases)]
    n_hit = rtl_vectors(pick, blocks, e, e17c, e15, e14, run17, run_dir / "rtl")
    out = simulate("tb_window_checker", ("tb/E6.7/tb_window_checker.v", "rtl/E6.7/window_checker.v", "rtl/E6.5/input_sum.v"),
                   [f"-DNCASE={len(pick)}", f"-DNINF={e.rtl_inferences}"], run_dir / "rtl")
    (run_dir / "rtl" / "sim.txt").write_text(out, encoding="utf-8")
    g1 = tuple(int(x) for x in re.search(r"RESULT (\d+) mismatches of (\d+) vectors", out).groups())
    log.info("F: RTL against the integer model, tiles and chips %s at t/t0 %g: %d mismatches of %d vectors (%d inferences past a limit)", pick, e.rtl_t, *g1, n_hit)
    want = register_vectors((int(ids[stages[0]][0]), 0), blocks, e, e17c, e15, e14, run17, run_dir / "registers")
    simulate("tb_registers", ("tb/E6.7/tb_registers.v", "rtl/E6.7/window_checker.v"), [f"-DNTEST={len(SELF_TEST)}", f"-DNSTR={e.stuck_inferences}"], run_dir / "registers")
    registers(run_dir, want, log)
    area = synthesis(run_dir, e, log)
    log.info("G1 (RTL equals the integer model): %s", g1[0] == 0)
    log.info("G2 (healthy windows reported over the network within %.4f of the float rule at every age): %s (largest %.5f)", e.g2_rate, g2 <= e.g2_rate, g2)
    log.info("G3 (setup met at %.0f ns): %s", e.clock_ns, all(v.get("worst_slack_ns", -1.0) >= 0.0 for v in area.values()))
    log.info("G4 (every sound group passes the self-test): %s", all(bool(res[b][2].all()) for b in range(nb)))
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
