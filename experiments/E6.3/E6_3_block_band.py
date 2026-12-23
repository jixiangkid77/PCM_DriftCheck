#!/usr/bin/env python3
"""E6.3: the block-aware band in hardware.

E14 found that the band keeps its false-alarm rate on a trained network only when rho(t) comes
from the block's own weights and inputs (bandw), while E11's rho(t) of the synthetic arrays
does not carry over. The checker of E6 stores one band in a case table (pwl_band.v). Here the
table becomes writable (rtl/E6.3/pwl_band_rf.v, rtl/E6.3/checker_top_rf.v): it is written once per array
after programming with theta0 times that array's rho_w(t).

  M  rho_w(t) of every E14 block (direct readout, one read state per time point) on 129 points
     uniform in ln t over t/t0 = 1 ... 1e6, from E14's formula and E11's laws; equal to E14's
     records at the decades (R0a). Tables of 8, 16 and 32 segments at E6.4's 8-bit design
     (theta0_code, 3 fraction bits); the largest relative error of the table against
     theta0_code rho_w(t) per block, with E6's predicted false-alarm change; and the error of
     the shared table (E11's rho) against each block's own band.
  F  Bit-true vectors (all segment and fraction codes, random column codes) for three tables
     per network, 32 and 8 segments; Icarus simulation of tb/E6.3/tb_checker_top_rf.v against the
     integer model.
  S  yosys + sky130_fd_sc_hd synthesis (typical corner) of the E6.1 checker (control, R0b),
     the checker with the writable table (8, 16, 32 segments) and the table alone; OpenSTA at
     a 10 ns clock where 'sta' is available.

Run from the project root:

    python experiments/E6.3/E6_3_block_band.py
    python experiments/E6.3/E6_3_block_band.py --smoke      (pipeline check: 4 blocks per network, 64 vectors per table)

Outputs: results/E6.3/<runstamp>/{config.json, layers.json, blocks.csv, tables.json, rtl/, synth/,
area.json}, logs/E6.3/E6.3_<runstamp>.log.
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

import E14_workload as W14  # noqa: E402
from E6_3_config import E6_1_CONTROL, E6_4_RUN, E14_RUN, GE_UM2, NSL_GRID, E63Config  # noqa: E402
from E6_config import E6Config  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E10_detection_bound import var_parts  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
from E14_config import INPUT_SHA256, NETWORKS, E14Config  # noqa: E402


def t_points(e63):
    """129 points uniform in ln t over [1, t_max] and the decades, sorted."""
    Lmax = math.log(e63.t_max_rel)
    fine = list(np.exp(np.linspace(0.0, Lmax, e63.n_fine)))
    dec = [10.0 ** k for k in range(int(round(math.log10(e63.t_max_rel))) + 1)]
    allt = sorted(set([float(x) for x in fine]) | set(dec))
    return fine, dec, allt


def rho_curves(lw, blocks, Wn, Xc, e14, nT):
    """E14's rho_w of every block at every time point of the laws."""
    m, c = e14.m, e14.c
    lam = c / m
    out = []
    for bi, (n_, r0, c0, cb) in enumerate(blocks):
        Wb = Wn[n_][r0:r0 + e14.tile, c0:c0 + cb].astype(np.float64)
        R, C = Wb.shape
        K = C // m
        X = Xc[bi].astype(np.float64) / (2 ** e14.dac_bits - 1)
        XX = X * X
        w3 = Wb.reshape(R, K, m)
        U2 = np.clip(lam * w3.sum(axis=2), -1.0, 1.0)
        v = lw["v"]
        s2 = []
        for ti in range(nT):
            h = lw["h"][ti]
            mu = np.interp(U2, v, h) - lam * np.interp(w3, v, h).sum(axis=2)
            var = var_parts(lw["ve"][ti], v, w3, U2, lam, 1, False)
            s2.append(float(((X @ mu) ** 2).mean() + (XX @ var).mean()))
        out.append(np.sqrt(np.array(s2) / s2[0]))
    return np.array(out)


def seg_u_of_L(L, Lmax, nsl, ub):
    nseg = 1 << nsl
    x = np.clip(L / Lmax, 0.0, 1.0 - 1e-12) * nseg
    seg = np.minimum(x.astype(int), nseg - 1)
    u = np.minimum(((x - seg) * (1 << ub)).astype(int), (1 << ub) - 1)
    return seg, u


def pwl_int(base, dlt, seg, u, ub):
    return base[seg] + ((dlt[seg] * u) >> ub)


def table_of(f_nodes):
    base = np.round(f_nodes[:-1]).astype(np.int64)
    dlt = np.round(f_nodes[1:]).astype(np.int64) - base
    return base, dlt


def tool(cmd, cwd=None):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)


def file_hashes(paths):
    return {str(p.relative_to(ROOT)): (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None)
            for p in paths}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E6.3")
    args = ap.parse_args()
    e63, e14, e6 = E63Config(), E14Config(), E6Config()
    inputs = [ROOT / "experiments" / n for n in (
        "E6.3/E6_3_block_band.py", "E6.3/E6_3_config.py", "E6.3/E6_3_protocol.md", "E6.3/independent/e63_check.py",
        "E14/E14_workload.py", "E14/E14_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py",
        "E10/E10_detection_bound.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py", "E6/E6_config.py")] + \
        [ROOT / "rtl" / n for n in ("E6.3/pwl_band_rf.v", "E6.3/checker_top_rf.v", "E6.3/pwl_band_rf2.v",
        "E6.3/checker_top_rf2.v",
                                     "E6/drift_checker.v", "E6/pwl_band.v",
                                     "E6/checker_top.v",
                                     "E6/pwl_case.vh")] + [ROOT / "tb" / "E6.3" / "tb_checker_top_rf.v"] + \
        [ROOT / E14_RUN / "records" / "detection.npz", ROOT / E14_RUN / "partial" / "detection.json",
         ROOT / E6_4_RUN / "design.json"]
    h0 = file_hashes(inputs)
    missing = [k for k, v in h0.items() if v is None]
    data_ok = {n: (W14.DATA / n).exists() and hashlib.sha256((W14.DATA / n).read_bytes()).hexdigest() == s
               for n, s in INPUT_SHA256.items()}
    if (missing and not args.smoke) or not all(data_ok.values()):
        print("E6.3: inputs missing or changed: " + ", ".join(missing + [n for n, ok in data_ok.items() if not ok]),
              file=sys.stderr)
        return 1
    paths = io_utils.resolve_paths(args.out, exp="E6.3", suffix="_smoke" if args.smoke else "")
    run_dir, runstamp = paths.run_dir, paths.runstamp
    log = io_utils.get_logger("E6.3", paths.logs / f"E6.3_{runstamp}.log")
    snap = io_utils.config_snapshot(e63, vars(args), {"runstamp": runstamp, "nsl_grid": list(NSL_GRID),
                                                      "e14_run": E14_RUN, "e6_4_run": E6_4_RUN,
                                                      "e6_1_control": E6_1_CONTROL,
                                                      "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
    for k in ("python", "numpy", "platform"):
        snap.pop(k, None)
    io_utils.save_json(snap, run_dir / "config.json")
    yv = tool(["yosys", "-V"])
    has_yosys = yv.returncode == 0
    has_sta = tool(["sh", "-c", "command -v sta"]).returncode == 0
    has_iv = tool(["sh", "-c", "command -v iverilog"]).returncode == 0
    log.info("E6.3 run %s starting (smoke=%s); iverilog %s, yosys %s, sta %s", runstamp, args.smoke,
             "found" if has_iv else "not found", "found" if has_yosys else "not found",
             "found" if has_sta else "not found")
    t_start = time.perf_counter()

    # ---------------- M: rho_w per block, tables, errors ----------------
    fine, dec, allt = t_points(e63)
    i_fine = [allt.index(t) for t in fine]
    i_dec = [allt.index(t) for t in dec]
    e9, e11 = E9Config(), E11Config()
    if args.smoke:                       # coarser laws: the smoke run checks the pipeline, not R0a
        e9 = dataclasses.replace(e9, law_rows=40_000)
        e11 = dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
        fine = fine[::4]
        allt = sorted(set(fine) | set(dec))
        i_fine = [allt.index(t) for t in fine]
        i_dec = [allt.index(t) for t in dec]
    lw = build_laws(0, E11_VARIANTS[0], e9, e11, allt)
    log.info("laws at %d time points (%.0f s)", len(allt), time.perf_counter() - t_start)
    rho_e11 = np.asarray(lw["base"][("band_direct", e63.read)], float)
    design = json.loads((ROOT / E6_4_RUN / "design.json").read_text(encoding="utf-8"))["variants"]["b8_pwl"]
    theta0_code = float(design["theta0_code"])
    assert int(design["WR"]) == e63.by + e63.logm + 2 + 3
    meta = json.loads((ROOT / E14_RUN / "partial" / "detection.json").read_text(encoding="utf-8"))
    Z = np.load(ROOT / E14_RUN / "records" / "detection.npz")
    blocks_all = [tuple(b) for b in meta["blocks"]]
    sel = list(range(len(blocks_all))) if not args.smoke else [0, 20, 45, 69]
    Lmax = math.log(e63.t_max_rel)
    Lf = np.log(np.array(fine))
    phi = math.exp(-e63.z0 ** 2 / 2) / math.sqrt(2 * math.pi)
    rows, tables, r0a = [], {}, 0.0
    for net in NETWORKS:
        Wt, T, R = W14.load_inputs(net)
        specs = W14.layer_specs(Wt)
        M0 = {n: W14.as_matrix(Wt[sp[0]]) for n, sp in specs.items()}
        cal_idx, _, _ = W14.splits(e14, len(T["y"]))
        aq = W14.dac_scales(Wt, M0, specs, T, R, cal_idx, e14)
        blocks = W14.choose_blocks(specs, e14)
        assert blocks == blocks_all
        hw = W14.output_sizes(Wt, M0, specs, T, R, cal_idx)
        pc = W14.sample_positions(blocks, specs, hw, len(cal_idx), e14.n_cal, e14, 0)
        bsel = [blocks[i] for i in sel]
        Xc = W14.block_inputs(Wt, M0, specs, T, R, cal_idx, bsel, [pc[i] for i in sel], aq, e14)
        Wn = {n_: M0[n_].astype(np.float64) / W14.mapping_scale(M0[n_].astype(np.float64)) for n_ in {b[0] for b in bsel}}
        rho = rho_curves(lw, bsel, Wn, Xc, e14, len(allt))
        for j, bi in enumerate(sel):
            rec = Z[f"{net}__{bi}__rho_w"]
            r0a = max(r0a, float(np.max(np.abs(rho[j][i_dec] / rec - 1.0))))
            row = {"network": net, "block": bi, "layer": blocks[bi][0], "row0": blocks[bi][1], "col0": blocks[bi][2],
                   "rho_w_min": float(rho[j][i_fine].min()), "rho_w_max": float(rho[j][i_fine].max()),
                   "rho_w_last": float(rho[j][i_fine][-1]), "rho_e11_last": float(rho_e11[i_fine][-1]),
                   "shared_table_error_max": float(np.max(np.abs(rho_e11[i_fine] / rho[j][i_fine] - 1.0)))}
            for fb in e63.fb_grid:
                WR = e63.by + e63.logm + 2 + fb
                f_ex = theta0_code * rho[j][i_fine] * (1 << fb)
                for nsl in NSL_GRID:
                    step = (len(fine) - 1) >> nsl
                    base, dlt = table_of(f_ex[::step])
                    ok = bool(base.min() >= 0 and base.max() < 2 ** WR and np.abs(dlt).max() < 2 ** (WR - 1))
                    seg, u = seg_u_of_L(Lf, Lmax, nsl, e63.ub)
                    f_hw = pwl_int(base, dlt, seg, u, e63.ub).astype(float)
                    eps = np.abs(f_hw - f_ex) / f_ex
                    key = f"fb{fb}_nsl{nsl}"
                    row[f"eps_max_{key}"] = float(eps.max())
                    row[f"dfpr_pred_max_{key}"] = float(2 * phi * e63.z0 * eps.max())
                    row[f"in_range_{key}"] = ok
                    row[f"dlt_negative_{key}"] = int((dlt < 0).sum())
                    tables[f"{net}|{bi}|{fb}|{nsl}"] = {"base": base.tolist(), "dlt": dlt.tolist()}
            rows.append(row)
        log.info("%s: rho_w of %d blocks", net, len(sel))
    with open(run_dir / "blocks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    io_utils.save_json({"theta0_code": theta0_code, "fb_grid": list(e63.fb_grid), "ub": e63.ub, "t_fine": fine,
                        "rho_e11": rho_e11[i_fine].tolist(), "tables": tables}, run_dir / "tables.json")
    log.info("R0a: rho_w at the decades against E14's records, largest relative difference %.2e", r0a)
    for fb in e63.fb_grid:
        for nsl in NSL_GRID:
            key = f"fb{fb}_nsl{nsl}"
            e_ = np.array([r[f"eps_max_{key}"] for r in rows])
            log.info("tables of %d segments, %d fraction bits: largest error %.4f (median %.4f), predicted dFPR at most "
                     "%.5f, blocks above %.2f: %d of %d, in range %s, negative slopes in %d tables", 1 << nsl, fb,
                     e_.max(), float(np.median(e_)), max(r[f"dfpr_pred_max_{key}"] for r in rows), e63.eps_f_target,
                     int((e_ > e63.eps_f_target).sum()), len(rows), all(r[f"in_range_{key}"] for r in rows),
                     sum(1 for r in rows if r[f"dlt_negative_{key}"] > 0))
    sh = np.array([r["shared_table_error_max"] for r in rows])
    log.info("shared table (E11's rho) against the block's own band: largest error %.3f, median %.3f", sh.max(),
             float(np.median(sh)))

    # ---------------- F: RTL against the integer model ----------------
    rtl_dir = run_dir / "rtl"
    rtl_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(np.random.SeedSequence([e63.seed, 1]))
    m_ = 1 << e63.logm
    WRr = e63.by + e63.logm + 2
    g1 = {}
    for fb, nsl, kind in [(f_, n_, k_) for f_ in e63.fb_grid for n_ in (5, 3) for k_ in ("rf", "rf2")]:
        WF = WRr + fb
        picks = []
        for net in NETWORKS:
            nb = [r["block"] for r in rows if r["network"] == net]
            picks += [(net, nb[0]), (net, nb[len(nb) // 2]), (net, nb[-1])][:e63.rtl_blocks]
        coef, vec = [], []
        nseg = 1 << nsl
        for ti, (net, bi) in enumerate(picks):
            tb_ = tables[f"{net}|{bi}|{fb}|{nsl}"]
            base, dlt = np.array(tb_["base"]), np.array(tb_["dlt"])
            for k in range(nseg):
                coef.append((int(base[k]) << WF) | (int(dlt[k]) & ((1 << WF) - 1)))
            su = [(s, u_) for s in range(nseg) for u_ in range(1 << e63.ub)]
            if args.smoke:
                su = [su[i] for i in rng.choice(len(su), 64, replace=False)]
            for s, u_ in su:
                yd = rng.integers(-e63.y_amp_data, e63.y_amp_data + 1, m_)
                yc = int(rng.integers(-e63.y_amp_ck, e63.y_amp_ck + 1))
                r_abs = abs((yc << e63.logm) - int(yd.sum()))
                f_ = int(base[s] + ((int(dlt[s]) * u_) >> e63.ub))
                al = int((r_abs << fb) > f_)
                yflat = 0
                for i, y_ in enumerate(yd):
                    yflat |= (int(y_) & ((1 << e63.by) - 1)) << (i * e63.by)
                word = ti
                for val, wdt in ((al, 1), (r_abs, WRr), (f_, WF), (s, nsl), (u_, e63.ub), (yc & ((1 << e63.by) - 1), e63.by),
                                 (yflat, m_ * e63.by)):
                    word = (word << wdt) | val
                vec.append(word)
        (rtl_dir / "coef_rf.hex").write_text("\n".join(f"{x:x}" for x in coef) + "\n", encoding="utf-8")
        (rtl_dir / "vectors_rf.hex").write_text("\n".join(f"{x:x}" for x in vec) + "\n", encoding="utf-8")
        if not has_iv:
            log.info("F (%d segments, %d fraction bits): not run (iverilog not found)", nseg, fb)
            continue
        tag = f"{kind}_fb{fb}_nsl{nsl}"
        cc = tool(["iverilog", "-g2005", "-o", str(rtl_dir / f"sim_{tag}"), f"-DNVEC={len(vec)}",
                   f"-DNTAB={len(picks)}", f"-Ptb_checker_top_rf.NSL={nsl}", f"-Ptb_checker_top_rf.FB={fb}"]
                  + (["-DRF2"] if kind == "rf2" else []) +
                  [str(ROOT / "tb" / "E6.3" / "tb_checker_top_rf.v"), str(ROOT / "rtl" / "E6.3" / f"checker_top_{kind}.v"),
                   str(ROOT / "rtl" / "E6.3" / f"pwl_band_{kind}.v"), str(ROOT / "rtl" / "E6" / "drift_checker.v")])
        if cc.returncode != 0:
            raise RuntimeError(f"iverilog: {cc.stderr[-800:]}")
        rs = tool(["vvp", f"sim_{tag}"], cwd=rtl_dir)
        (rtl_dir / f"sim_{tag}.txt").write_text(rs.stdout + rs.stderr, encoding="utf-8")
        mres = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", rs.stdout)
        g1[tag] = (int(mres.group(1)), int(mres.group(2))) if mres else None
        (rtl_dir / f"coef_rf_{tag}.hex").write_text((rtl_dir / "coef_rf.hex").read_text(), encoding="utf-8")
        (rtl_dir / f"vectors_rf_{tag}.hex").write_text((rtl_dir / "vectors_rf.hex").read_text(), encoding="utf-8")
        (rtl_dir / f"sim_{tag}").unlink(missing_ok=True)
        log.info("F %s (%d segments, %d fraction bits): %s tables %s, %s (alarms in %d of %d vectors)", kind, nseg, fb,
                 len(picks), picks, f"{g1[tag][0]} mismatches of {g1[tag][1]} vectors" if g1[tag] else "no result line",
                 sum((v >> (WRr + WF + nsl + e63.ub + e63.by + m_ * e63.by)) & 1 for v in vec), len(vec))
    for f_ in ("coef_rf.hex", "vectors_rf.hex"):
        (rtl_dir / f_).unlink(missing_ok=True)

    # ---------------- S: synthesis and timing ----------------
    lib = e6.liberty
    sdir = run_dir / "synth"
    sdir.mkdir(exist_ok=True)
    variants = [("checker_top_8_4_nsl5", "checker_top", ["E6/drift_checker.v", "E6/pwl_band.v", "E6/checker_top.v"],
                 {"BY": 8, "LOGM": 4, "NSL": 5})]
    for fb in e63.fb_grid:
        for nsl in NSL_GRID:
            variants.append((f"checker_top_rf_8_4_fb{fb}_nsl{nsl}", "checker_top_rf",
                             ["E6/drift_checker.v", "E6.3/pwl_band_rf.v", "E6.3/checker_top_rf.v"],
                             {"BY": 8, "LOGM": 4, "NSL": nsl, "FB": fb}))
            variants.append((f"pwl_band_rf_fb{fb}_nsl{nsl}", "pwl_band_rf", ["E6.3/pwl_band_rf.v"],
                             {"WR": e63.by + e63.logm + 2 + fb, "NSL": nsl}))
            variants.append((f"checker_top_rf2_8_4_fb{fb}_nsl{nsl}", "checker_top_rf2",
                             ["E6/drift_checker.v", "E6.3/pwl_band_rf2.v", "E6.3/checker_top_rf2.v"],
                             {"BY": 8, "LOGM": 4, "NSL": nsl, "FB": fb}))
            variants.append((f"pwl_band_rf2_fb{fb}_nsl{nsl}", "pwl_band_rf2", ["E6.3/pwl_band_rf2.v"],
                             {"WR": e63.by + e63.logm + 2 + fb, "NSL": nsl}))
    area = {}
    for tag, top, files, params in variants:
        if not has_yosys:
            log.info("S %s: not run (yosys not found)", tag)
            continue
        chp = " ".join(f"-set {k} {v}" for k, v in params.items())
        out_v = sdir / f"{tag}.v"
        ys = sdir / f"{tag}.ys"
        ys.write_text("\n".join([
            "read_verilog " + " ".join(f"rtl/{f}" for f in files),
            f"chparam {chp} {top}",
            f"hierarchy -top {top}",
            f"synth -top {top}",
            f"dfflibmap -liberty {lib}",
            f"abc -liberty {lib}",
            "opt_clean",
            f"stat -liberty {lib}",
            f"write_verilog -noattr {out_v.relative_to(ROOT)}",
        ]) + "\n", encoding="utf-8", newline="\n")
        rr = tool(["yosys", "-q", "-s", str(ys.relative_to(ROOT)), "-l", str((sdir / f"{tag}.log").relative_to(ROOT))],
                  cwd=ROOT)
        if rr.returncode != 0:
            raise RuntimeError(f"yosys {tag}: {(rr.stderr or rr.stdout)[-600:]}")
        txt = (sdir / f"{tag}.log").read_text(encoding="utf-8")
        cells = int(re.findall(r"Number of cells:\s+(\d+)", txt)[-1])
        a_um2 = float(re.findall(r"Chip area for (?:top )?module .*?: ([0-9.]+)", txt)[-1])
        last = txt.split("Printing statistics")[-1].split("=== design hierarchy ===")[0]
        nff = sum(int(x) for x in re.findall(r"sky130_fd_sc_hd__(?:df|dl)\w+\s+(\d+)", last))
        area[tag] = {"cells": cells, "area_um2": a_um2, "GE": a_um2 / GE_UM2, "flip_flops": nff}
        if has_sta and top.startswith("checker_top"):
            tcl = sdir / f"sta_{tag}.tcl"
            tcl.write_text("\n".join([
                f"read_liberty {lib}", f"read_verilog {out_v.relative_to(ROOT)}", f"link_design {top}",
                f"create_clock -name clk -period {e63.clock_ns:g} [get_ports clk]",
                "set_input_delay 0 -clock clk [all_inputs]", "set_output_delay 0 -clock clk [all_outputs]",
                "report_checks -path_delay max -digits 3", "report_worst_slack -max -digits 3", "exit"]) + "\n",
                encoding="utf-8", newline="\n")
            rs = tool(["sta", str(tcl.relative_to(ROOT))], cwd=ROOT)
            (sdir / f"sta_{tag}.txt").write_text(rs.stdout + rs.stderr, encoding="utf-8")
            mm = re.findall(r"worst slack(?:\s+max)?\s+(-?[0-9.]+)", rs.stdout + rs.stderr)
            if mm:
                area[tag]["worst_slack_ns"] = float(mm[-1])
                area[tag]["fmax_mhz"] = 1000.0 / (e63.clock_ns - float(mm[-1]))
        log.info("S %s: cells %d, area %.4f um2, %.1f GE, flip-flops %d%s", tag, cells, a_um2, a_um2 / GE_UM2, nff,
                 f", worst slack {area[tag]['worst_slack_ns']:.3f} ns, Fmax {area[tag]['fmax_mhz']:.1f} MHz"
                 if "worst_slack_ns" in area[tag] else "")
    io_utils.save_json(area, run_dir / "area.json")
    if "checker_top_8_4_nsl5" in area:
        c_ = area["checker_top_8_4_nsl5"]
        r0b = (c_["cells"] == E6_1_CONTROL["cells"] and abs(c_["area_um2"] - E6_1_CONTROL["area_um2"]) < 0.01
               and (not has_sta or abs(c_.get("worst_slack_ns", 1e9) - E6_1_CONTROL["slack_ns"]) < 0.001))
        log.info("R0b: control equals E6.1 (%d cells, %.4f um2, slack %.3f ns): %s", E6_1_CONTROL["cells"],
                 E6_1_CONTROL["area_um2"], E6_1_CONTROL["slack_ns"], r0b)
        for fb in e63.fb_grid:
            for nsl in NSL_GRID:
                for kind in ("rf", "rf2"):
                    a_ = area.get(f"checker_top_{kind}_8_4_fb{fb}_nsl{nsl}")
                    t_ = area.get(f"pwl_band_{kind}_fb{fb}_nsl{nsl}")
                    if a_ and t_:
                        log.info("%s, %d segments, %d fraction bits: checker with the writable table %.1f GE (%+.1f GE "
                                 "against the control); the table alone %.1f GE, %.1f GE per group when the %d groups of "
                                 "an array share it", kind, 1 << nsl, fb, a_["GE"], a_["GE"] - c_["GE"], t_["GE"],
                                 t_["GE"] / (e14.tile // e14.m), e14.tile // e14.m)
    log.info("G1: RTL against the integer model: %s", "; ".join(
        f"{k} {v[0]} mismatches of {v[1]}" for k, v in g1.items() if v) or "not run")
    for fb in e63.fb_grid:
        e5 = max(r[f"eps_max_fb{fb}_nsl5"] for r in rows)
        log.info("G2 (%d fraction bits): 32-segment tables within %.2f on every block: %s (largest %.4f)", fb,
                 e63.eps_f_target, e5 <= e63.eps_f_target, e5)
    log.info("E6.3 run %s finished (%.0f s)", runstamp, time.perf_counter() - t_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
