#!/usr/bin/env python3
"""E6.3 check R3: an independent check of one E6.3 run.

Written from experiments/E6.3/E6_3_protocol.md and the plan (experiments/E6.3/E6_3_config.py and the run's
config.json). The run code of E6.3 is neither imported nor copied. From the repository it uses
E14's frozen code and data (load_inputs, layer_specs, as_matrix, splits, dac_scales, choose_blocks,
output_sizes, sample_positions, block_inputs, mapping_scale), the plans of E9, E11 and E6.3, and
E11's law tables (build_laws; E11's laws are an input, not under test). Everything else is written
here: rho_w of the blocks (mean and variance of every row defect from the per-value tables), the
time grid, the segment tables, the integer evaluator, the errors, the decoding of the vector files
and their expected values, and the parsing of the synthesis and timing logs.

Command line (from the repository root):

    python experiments/E6.3/independent/e63_check.py --run results/E6.3/<runstamp> [--blocks N]

Checks:
  1  plan and files: config.json against the plan and the protocol, the input hashes;
  2  rho_w: laws on the run's time grid; rho_w of a subset of blocks per network (all blocks of a
     smoke run; --blocks N spread over the range, blocks 0 and the last always included) against
     E14's records at the decades (R0a);
  3  tables and errors: for that subset every table against tables.json and every column of
     blocks.csv; for the other blocks the internal consistency of tables.json and blocks.csv;
  4  RTL: coefficient words and vector files against tables.json, every vector decoded and its
     r_abs, f and alarm recomputed with the integer model, every simulation rerun;
  5  synthesis: cells, area and flip-flops from every yosys log, worst slacks from the OpenSTA
     reports, the control variant synthesized again and compared with E6.1;
  6  the lines of the log against the tables, the vectors and the synthesis logs.

Readings of the protocol where it leaves a choice:
  - the position of a time point in its segment is evaluated in floating point as
    x = ln t / ln t_max * 2^NSL, segment floor(x), fraction floor(256 (x - segment)); a note counts
    the points where exact arithmetic on the point index would give another (segment, fraction);
  - a smoke run uses E9's and E11's laws with 40000 law rows and 20000 reference draws, and every
    fourth point of the 129 (plus the decades);
  - the random column codes of the vectors are checked for their range, not regenerated.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import ast  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import NormalDist  # noqa: E402

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]

import E14_workload as W14  # noqa: E402
from pcm_drift.provenance import present_names, same_version  # noqa: E402
from E14_config import INPUT_SHA256, NETWORKS, E14Config  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
from E6_3_config import E14_RUN, E6_1_CONTROL, E6_4_RUN, GE_UM2, NSL_GRID, E63Config  # noqa: E402

TOL_RHO_REC = 1e-12     # rho_w at the decades against E14's records
TOL_CSV = 1e-9          # blocks.csv, relative
TOP_TAGS_CHECKER = ("rf", "rf2")
BLOCK_KEYS = ("rho_w_min", "rho_w_max", "rho_w_last", "rho_e11_last", "shared_table_error_max")
EXPECTED_HASHED = (
    ["experiments/" + n for n in ("E6.3/E6_3_block_band.py", "E6.3/E6_3_config.py", "E6.3/E6_3_protocol.md",
                                   "E6.3/independent/e63_check.py", "E14/E14_workload.py", "E14/E14_config.py",
                                   "E11/E11_false_alarm_control.py", "E11/E11_config.py",
                                   "E10/E10_detection_bound.py", "E9/E9_measured_statistics.py",
                                   "E9/E9_config.py", "E6/E6_config.py")]
    + ["rtl/" + n for n in ("E6.3/pwl_band_rf.v", "E6.3/checker_top_rf.v", "E6.3/pwl_band_rf2.v",
                            "E6.3/checker_top_rf2.v", "E6/drift_checker.v", "E6/pwl_band.v",
                            "E6/checker_top.v", "E6/pwl_case.vh")]
    + ["tb/E6.3/tb_checker_top_rf.v", E14_RUN + "/records/detection.npz", E14_RUN + "/partial/detection.json",
       E6_4_RUN + "/design.json"])


def short(text):
    """Names of the design files and testbenches without the folder of the experiment, which older runs do not give."""
    return re.sub(r"\b(rtl|tb)/E[\d.]+/", r"\1/", text)


# ----------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------
class Report:
    """One line per named item: values compared, values that differ, the worst case."""

    def __init__(self):
        self.rows, self.items = [], {}

    def _item(self, name):
        if name not in self.items:
            self.items[name] = dict(n=0, bad=0, dev=0.0, tol=None, where="")
            self.rows.append(("item", name))
        return self.items[name]

    def cmp(self, name, mine, ref, tol=0.0, rel=False, where=""):
        """Numbers (or arrays) equal within tol (absolute, or relative to |ref|); tol = 0 means exact."""
        it = self._item(name)
        it["tol"] = tol if tol else it["tol"]
        mine, ref = np.atleast_1d(np.asarray(mine, float)), np.atleast_1d(np.asarray(ref, float))
        if mine.shape != ref.shape:
            it["n"] += 1
            it["bad"] += 1
            it["dev"] = math.inf
            it["where"] = it["where"] or f"{where} shape {mine.shape} vs {ref.shape}"
            return
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.abs(mine - ref) / (np.abs(ref) if rel else 1.0)
        d = np.where(mine == ref, 0.0, d)
        d = np.where(np.isnan(d), np.inf, d).ravel()
        it["n"] += d.size
        if d.size == 0:
            return
        nb = int(np.count_nonzero(d > tol))
        it["bad"] += nb
        k = int(np.argmax(d))
        if d[k] > it["dev"]:
            it["dev"] = float(d[k])
        if nb and not it["where"]:
            it["where"] = f"{where} #{k}: {mine.ravel()[k]:.12g} vs {ref.ravel()[k]:.12g}".strip()

    def eq(self, name, mine, ref, where=""):
        """Exact equality of any two values (lists, strings, numbers)."""
        it = self._item(name)
        it["n"] += 1
        if not (mine == ref if not isinstance(mine, np.ndarray) else np.array_equal(mine, ref)):
            it["bad"] += 1
            it["where"] = it["where"] or f"{where} {str(mine)[:60]} vs {str(ref)[:60]}".strip()

    def cond(self, name, ok, where=""):
        it = self._item(name)
        it["n"] += 1
        if not ok:
            it["bad"] += 1
            it["where"] = it["where"] or where

    def note(self, name, text):
        self.rows.append(("note", name, text))

    def lines(self):
        out, bad = [], 0
        for r in self.rows:
            if r[0] == "note":
                out.append(f"(note) {r[1]:<93.93} {r[2]}")
                continue
            it = self.items[r[1]]
            txt = f"{it['n'] - it['bad']} agree, {it['bad']} of {it['n']} differ"
            if it["tol"] and it["n"]:
                txt += f", worst {it['dev']:.2g} (tol {it['tol']:g})"
            if it["bad"]:
                txt += f"; {it['where']}"
            bad += it["bad"] > 0
            out.append(f"{r[1]:<100.100} {txt:<60} {'ok' if not it['bad'] else 'DIFFER'}")
        return out, bad


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def close(printed, value):
    """Whether a printed number equals the value rounded to the printed decimals."""
    s = printed.strip()
    dec = len(s.split(".")[1].split("e")[0]) if "." in s else 0
    return abs(float(s) - value) <= 0.5 * 10.0 ** (-dec) * (1.0 + 1e-9) + 1e-12 * abs(value)


# ----------------------------------------------------------------------------------------
# models written from the protocol
# ----------------------------------------------------------------------------------------
def time_grid(cfg, smoke):
    """129 points uniform in ln t over 1 ... t_max, and the decades, sorted (smoke: every fourth fine point)."""
    top = math.log(cfg["t_max_rel"])
    fine = [float(x) for x in np.exp(np.linspace(0.0, top, cfg["n_fine"]))]
    dec = [10.0 ** k for k in range(int(round(math.log10(cfg["t_max_rel"]))) + 1)]
    if smoke:
        fine = fine[::4]
    allt = sorted(set(fine) | set(dec))
    return fine, dec, allt


def rho_of_block(lw, Wb, Xin, m, c):
    """rho_w(t) = sqrt(s2(t) / s2(t0)): s2 is the mean over calibration inputs of (x.mu)^2 + (x^2).var, with the
    mean and variance of every row defect from the per-value tables of the law at that time point."""
    lam = c / m
    R, C = Wb.shape
    w3 = Wb.reshape(R, C // m, m)
    U = np.clip(lam * w3.sum(axis=2), -1.0, 1.0)
    v, X2 = lw["v"], Xin * Xin
    s2 = []
    for h, ve in zip(lw["h"], lw["ve"]):
        mu = np.interp(U, v, h) - lam * np.interp(w3, v, h).sum(axis=2)
        var = np.interp(U, v, ve) + lam ** 2 * np.interp(w3, v, ve).sum(axis=2)
        s2.append(float(np.mean((Xin @ mu) ** 2) + np.mean(X2 @ var)))
    s2 = np.array(s2)
    return np.sqrt(s2 / s2[0])


def positions(L, top, nsl, ub):
    nseg = 1 << nsl
    x = np.clip(L / top, 0.0, 1.0 - 1e-12) * nseg
    seg = np.minimum(np.floor(x).astype(np.int64), nseg - 1)
    u = np.minimum(np.floor((x - seg) * (1 << ub)).astype(np.int64), (1 << ub) - 1)
    return seg, u


def exact_positions(n, nsl, ub):
    nseg = 1 << nsl
    idx = np.array([min((j * nseg * (1 << ub)) // (n - 1), nseg * (1 << ub) - 1) for j in range(n)], np.int64)
    return idx >> ub, idx & ((1 << ub) - 1)


def make_table(f_nodes):
    r = np.rint(f_nodes).astype(np.int64)
    return r[:-1], r[1:] - r[:-1]


def evaluate(base, dlt, seg, u, ub):
    return base[seg] + ((dlt[seg] * u) >> ub)


def sext(x, bits):
    return x - (1 << bits) if x >> (bits - 1) else x


def read_hex(path):
    return [int(s, 16) for s in Path(path).read_text().split()]


# ----------------------------------------------------------------------------------------
# logs of the tools
# ----------------------------------------------------------------------------------------
def parse_yosys(txt):
    """Cells, area (um2) and flip-flops of the top module from the last statistics of a yosys log."""
    last = txt.split("Printing statistics.")[-1]
    tot = last.split("=== design hierarchy ===")[-1]
    cells = int(re.findall(r"Number of cells:\s+(\d+)", tot)[-1])
    area = float(re.findall(r"Chip area for (?:top )?module [^\n]*?:\s+([0-9.]+)", last)[-1])
    ff = sum(int(n) for _, n in re.findall(r"sky130_fd_sc_hd__((?:df|dl)\w*)\s+(\d+)", tot))
    return cells, area, ff


def parse_sta(txt):
    worst = re.findall(r"worst slack max\s+(-?\d+\.\d+)", txt)
    path = re.findall(r"(-?\d+\.\d+)\s+slack \((MET|VIOLATED)\)", txt)
    return (float(worst[-1]) if worst else None), (path[-1] if path else None)


def tag_params(tag):
    """Top module, files and parameters that the synthesis script of a tag must carry."""
    f = {"rf": ["E6.3/pwl_band_rf.v", "E6.3/checker_top_rf.v"], "rf2": ["E6.3/pwl_band_rf2.v",
    "E6.3/checker_top_rf2.v"]}
    if tag == "checker_top_8_4_nsl5":
        return "checker_top", ["E6/drift_checker.v", "E6/pwl_band.v",
        "E6/checker_top.v"], {"BY": 8, "LOGM": 4, "NSL": 5}
    m = re.fullmatch(r"checker_top_(rf2?)_8_4_fb(\d)_nsl(\d)", tag)
    if m:
        return (f"checker_top_{m[1]}", ["E6/drift_checker.v"] + f[m[1]],
                {"BY": 8, "LOGM": 4, "NSL": int(m[3]), "FB": int(m[2])})
    m = re.fullmatch(r"pwl_band_(rf2?)_fb(\d)_nsl(\d)", tag)
    if m:
        return f"pwl_band_{m[1]}", [f[m[1]][0]], {"WR": 8 + 4 + 2 + int(m[2]), "NSL": int(m[3])}
    return None


def run(cmd, cwd=None):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)


# ----------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="independent check of one E6.3 run")
    ap.add_argument("--run", required=True)
    ap.add_argument("--blocks", type=int, default=6, help="blocks per network recomputed (a smoke run: all of its blocks)")
    args = ap.parse_args()
    run_dir = (REPO / args.run).resolve() if not Path(args.run).is_absolute() else Path(args.run)
    rep = Report()
    plan, e14 = E63Config(), E14Config()
    cfg_all = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg, smoke, stamp = cfg_all["config"], bool(cfg_all["cli_args"]["smoke"]), cfg_all["runstamp"]
    ub, by, logm = plan.ub, plan.by, plan.logm
    WRr = by + logm + 2
    mgrp = 1 << logm

    # ---------------- 1: plan and files ----------------
    print(f"E6.3 independent check of {run_dir.name}", file=sys.stderr)
    rep.eq("config.json: the run's configuration equals E6_3_config",
           cfg, json.loads(json.dumps(dataclasses.asdict(plan))))
    rep.eq("config.json: protocol constants (129 points to 1e6, FB 3 and 5, 2 % target, 10 ns, 8-bit codes)",
           (cfg["n_fine"], cfg["t_max_rel"], cfg["fb_grid"], cfg["eps_f_target"], cfg["clock_ns"], cfg["by"], cfg["logm"],
            cfg["ub"], cfg["read"], cfg["rtl_blocks"]),
           (129, 1e6, [3, 5], 0.02, 10.0, 8, 4, 8, "per_time", 3))
    rep.cmp("config.json: z0 is the two-sided 1 % point of the normal", cfg["z0"], NormalDist().inv_cdf(0.995), 1e-12)
    rep.eq("config.json: NSL grid, E14 run, E6.4 run, control values",
           (cfg_all["nsl_grid"], cfg_all["e14_run"], cfg_all["e6_4_run"], cfg_all["e6_1_control"]),
           ([3, 4, 5], E14_RUN, E6_4_RUN, {"cells": 790, "area_um2": 7333.2832, "slack_ns": 3.028}))
    rep.eq("plan: control equals E6.1 (790 cells, 7333.2832 um2, 3.028 ns)", dict(E6_1_CONTROL),
           {"cells": 790, "area_um2": 7333.2832, "slack_ns": 3.028})
    rep.eq("plan: GE is the area of sky130 nand2_1", GE_UM2, 3.7536)
    hashed = present_names(cfg_all["input_sha256"])
    rep.eq("config.json: the hashed inputs are the files of the plan", sorted(map(short, hashed)), sorted(map(short, EXPECTED_HASHED)))
    absent = []
    for k, h in hashed.items():
        if h is None:
            absent.append(k)
        else:
            rep.cond("config.json: hashed inputs equal the files or a version of them in the history", same_version(REPO, k, h), k)
    if absent:
        rep.note("config.json: inputs not present when the run started", ", ".join(absent))
    for n, h in INPUT_SHA256.items():
        rep.cond("E14 data files equal the frozen SHA-256", (W14.DATA / n).exists() and sha(W14.DATA / n) == h, n)
    fine, dec, allt = time_grid(cfg, smoke)
    i_fine, i_dec = [allt.index(t) for t in fine], [allt.index(t) for t in dec]
    design = json.loads((REPO / E6_4_RUN / "design.json").read_text(encoding="utf-8"))["variants"]["b8_pwl"]
    theta0 = float(design["theta0_code"])
    rep.eq("E6.4 design: 8-bit PWL, WR 17", (design["bits_checksum"], design["bits_data"], design["mode"], design["WR"]),
           (8, 8, "pwl", 17))
    rep.note("run", f"{'smoke' if smoke else 'full'} run {stamp}; {len(fine)} fine points, {len(allt)} time points; "
                    f"theta0_code {theta0:g}")

    rows = list(csv.DictReader(open(run_dir / "blocks.csv", encoding="utf-8")))
    cols = ["network", "block", "layer", "row0", "col0", *BLOCK_KEYS]
    for fb in plan.fb_grid:
        for nsl in NSL_GRID:
            cols += [f"{q}_fb{fb}_nsl{nsl}" for q in ("eps_max", "dfpr_pred_max", "in_range", "dlt_negative")]
    rep.eq("blocks.csv: columns", list(rows[0].keys()), cols)
    tj = json.loads((run_dir / "tables.json").read_text(encoding="utf-8"))
    tabs = tj["tables"]
    rep.cmp("tables.json: theta0_code equals E6.4's", tj["theta0_code"], theta0)
    rep.eq("tables.json: fb_grid and ub", (tj["fb_grid"], tj["ub"]), ([3, 5], 8))
    rep.cmp("tables.json: t_fine is the time grid", tj["t_fine"], fine, 1e-12, rel=True)
    nets_rows = {net: [r for r in rows if r["network"] == net] for net in NETWORKS}
    rep.eq("blocks.csv: networks in the order of E14", [r["network"] for r in rows],
           [n for n in NETWORKS for _ in nets_rows[n]])
    rep.eq("blocks.csv: the blocks are 0 ... 69 (a full run) or four of them (a smoke run)",
           [[int(r["block"]) for r in nets_rows[n]] for n in NETWORKS],
           [[0, 20, 45, 69]] * 2 if smoke else [list(range(70))] * 2)
    rep.eq("tables.json: the set of tables is blocks x FB x NSL", sorted(tabs), sorted(
        f"{r['network']}|{r['block']}|{fb}|{nsl}" for r in rows for fb in plan.fb_grid for nsl in NSL_GRID))

    # ---------------- 2 and 3: rho_w, tables, errors ----------------
    e9, e11 = E9Config(), E11Config()
    if smoke:
        e9 = dataclasses.replace(e9, law_rows=40_000)
        e11 = dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
    print("building laws ...", file=sys.stderr)
    lw = build_laws(0, E11_VARIANTS[0], e9, e11, allt)
    rho_e11 = np.asarray(lw["base"][("band_direct", plan.read)], float)[i_fine]
    rep.cmp("tables.json: rho_e11 (E11's band_direct law at the time grid)", tj["rho_e11"], rho_e11, TOL_CSV, rel=True)
    Z = np.load(REPO / E14_RUN / "records" / "detection.npz")
    top = math.log(cfg["t_max_rel"])
    Lf = np.log(np.array(fine))
    phi = NormalDist().pdf(plan.z0)
    csvrow = {(r["network"], int(r["block"])): r for r in rows}
    mine_rho, r0a = {}, 0.0
    for net in NETWORKS:
        idx = [int(r["block"]) for r in nets_rows[net]]
        if smoke or args.blocks >= len(idx):
            pick = idx
        else:
            pos = sorted(set(int(round(p)) for p in np.linspace(0, len(idx) - 1, args.blocks)))
            pick = [idx[p] for p in pos]
        Wt, T, R = W14.load_inputs(net)
        specs = W14.layer_specs(Wt)
        M0 = {n: W14.as_matrix(Wt[sp[0]]) for n, sp in specs.items()}
        cal_idx, _, _ = W14.splits(e14, len(T["y"]))
        aq = W14.dac_scales(Wt, M0, specs, T, R, cal_idx, e14)
        blocks = W14.choose_blocks(specs, e14)
        rep.eq("blocks.csv: layer and tile origin of every block equal E14's block list",
               [(r["layer"], int(r["row0"]), int(r["col0"])) for r in nets_rows[net]],
               [(blocks[i][0], blocks[i][1], blocks[i][2]) for i in idx], net)
        hw = W14.output_sizes(Wt, M0, specs, T, R, cal_idx)
        pc = W14.sample_positions(blocks, specs, hw, len(cal_idx), e14.n_cal, e14, 0)
        Xc = W14.block_inputs(Wt, M0, specs, T, R, cal_idx, [blocks[i] for i in pick], [pc[i] for i in pick], aq, e14)
        Wn = {n: M0[n].astype(np.float64) / W14.mapping_scale(M0[n].astype(np.float64)) for n in {blocks[i][0] for i in pick}}
        for j, bi in enumerate(pick):
            n_, r0, c0, cb = blocks[bi]
            Wb = Wn[n_][r0:r0 + e14.tile, c0:c0 + cb]
            X = Xc[j].astype(np.float64) / (2 ** e14.dac_bits - 1)
            rho = rho_of_block(lw, Wb, X, e14.m, e14.c)
            mine_rho[(net, bi)] = rho
            rec = Z[f"{net}__{bi}__rho_w"]
            rep.cmp("R0a: rho_w at the decades equals E14's records (subset of blocks)", rho[i_dec], rec, TOL_RHO_REC,
                    rel=True, where=f"{net} {bi}")
            r0a = max(r0a, float(np.max(np.abs(rho[i_dec] / rec - 1.0))))
            rf = rho[i_fine]
            r = csvrow[(net, bi)]
            rep.cmp("blocks.csv: rho_w_min, rho_w_max, rho_w_last, rho_e11_last, shared_table_error_max (subset)",
                    [float(r[k]) for k in BLOCK_KEYS],
                    [rf.min(), rf.max(), rf[-1], rho_e11[-1], np.max(np.abs(rho_e11 / rf - 1.0))], TOL_CSV, rel=True,
                    where=f"{net} {bi}")
            for fb in plan.fb_grid:
                WR = WRr + fb
                f_ex = theta0 * rf * (1 << fb)
                for nsl in NSL_GRID:
                    step = (len(fine) - 1) >> nsl
                    base, dlt = make_table(f_ex[::step])
                    t = tabs[f"{net}|{bi}|{fb}|{nsl}"]
                    w = f"{net} {bi} FB {fb} NSL {nsl}"
                    rep.eq("tables: base of every table (subset) equals tables.json", base.tolist(), t["base"], w)
                    rep.eq("tables: dlt of every table (subset) equals tables.json", dlt.tolist(), t["dlt"], w)
                    seg, u = positions(Lf, top, nsl, ub)
                    eps = np.abs(evaluate(base, dlt, seg, u, ub) - f_ex) / f_ex
                    k = f"fb{fb}_nsl{nsl}"
                    ok = bool(base.min() >= 0 and base.max() < 2 ** WR and np.abs(dlt).max() < 2 ** (WR - 1))
                    rep.cmp("blocks.csv: eps_max and predicted dFPR (subset)", [float(r[f"eps_max_{k}"]),
                            float(r[f"dfpr_pred_max_{k}"])], [eps.max(), 2 * phi * plan.z0 * eps.max()], TOL_CSV, rel=True,
                            where=w)
                    rep.eq("blocks.csv: in_range and dlt_negative (subset)", (r[f"in_range_{k}"], r[f"dlt_negative_{k}"]),
                           (str(ok), str(int((dlt < 0).sum()))), w)
                    if (net, bi) == (next(iter(NETWORKS)), pick[0]) and fb == plan.fb_grid[0]:
                        s2, u2 = exact_positions(len(fine), nsl, ub)
                        rep.note(f"positions: float against exact index arithmetic, NSL {nsl}",
                                 f"{int(((seg != s2) | (u != u2)).sum())} of {len(fine)} points differ in (segment, fraction)")
    rep.note("R0a", f"rho_w at the decades against E14's records: largest relative difference {r0a:.2e} over "
                    f"{len(mine_rho)} blocks of {len(rows)}")
    # every block: consistency of tables.json and blocks.csv
    for r in rows:
        for fb in plan.fb_grid:
            WR = WRr + fb
            for nsl in NSL_GRID:
                t = tabs[f"{r['network']}|{r['block']}|{fb}|{nsl}"]
                base, dlt = np.array(t["base"], np.int64), np.array(t["dlt"], np.int64)
                k, w = f"fb{fb}_nsl{nsl}", f"{r['network']} {r['block']} {k}"
                rep.eq("tables.json: 2^NSL segments, nodes continuous (base[k+1] = base[k] + dlt[k])",
                       (len(base), len(dlt), bool(np.array_equal(base[1:], base[:-1] + dlt[:-1]))),
                       (1 << nsl, 1 << nsl, True), w)
                ok = bool(base.min() >= 0 and base.max() < 2 ** WR and np.abs(dlt).max() < 2 ** (WR - 1))
                rep.eq("blocks.csv: in_range and dlt_negative from tables.json (all blocks)",
                       (r[f"in_range_{k}"], r[f"dlt_negative_{k}"]), (str(ok), str(int((dlt < 0).sum()))), w)
                e_, d_ = float(r[f"eps_max_{k}"]), float(r[f"dfpr_pred_max_{k}"])
                rep.cond("blocks.csv: eps_max positive and finite, dFPR = 2 phi(z0) z0 eps (all blocks)",
                         0 < e_ < 1 and abs(d_ - 2 * phi * plan.z0 * e_) <= 1e-9 * d_, w)
    rep.note("tables", f"{len(mine_rho)} of {len(rows)} blocks recomputed from rho_w; the other blocks only for "
                       f"consistency (their rho_w is not rebuilt)")

    # ---------------- 4: RTL ----------------
    rtl = run_dir / "rtl"
    logtxt = (REPO / "logs" / "E6.3" / f"E6.3_{stamp}.log").read_text(encoding="utf-8")
    logl = [re.sub(r"^\[[^\]]*\] \w+ ", "", s) for s in logtxt.splitlines()]
    flines = {}
    for s in logl:
        m = re.match(r"F (rf2?) \((\d+) segments, (\d+) fraction bits\): (\d+) tables (\[.*?\]), (.*?) \(alarms in (\d+) "
                     r"of (\d+) vectors\)", s)
        if m:
            flines[f"{m[1]}_fb{m[3]}_nsl{int(m[2]).bit_length() - 1}"] = m
    want_tags = sorted(f"{k}_fb{fb}_nsl{n}" for k in TOP_TAGS_CHECKER for fb in plan.fb_grid for n in (5, 3))
    sims = sorted(p.stem[4:] for p in rtl.glob("sim_*.txt"))
    rep.eq("rtl: simulations of the run (rf and rf2, FB 3 and 5, 32 and 8 segments)", sims, want_tags)
    rep.eq("rtl: one F line per simulation in the log", sorted(flines), want_tags)
    alarms_mine, resim = {}, {}
    names = {n: [int(r["block"]) for r in nets_rows[n]] for n in NETWORKS}
    want_picks = [(n, names[n][i]) for n in NETWORKS for i in (0, len(names[n]) // 2, len(names[n]) - 1)]
    for tag in want_tags:
        m = re.fullmatch(r"(rf2?)_fb(\d)_nsl(\d)", tag)
        kind, fb, nsl = m[1], int(m[2]), int(m[3])
        nseg, WF = 1 << nsl, WRr + fb
        if tag not in flines or not (rtl / f"vectors_rf_{tag}.hex").exists():
            rep.cond("rtl: files of every simulation present", False, tag)
            continue
        picks = [tuple(p) for p in ast.literal_eval(flines[tag][5])]
        rep.eq("rtl: tables of a simulation are the first, middle and last block of each network", picks, want_picks, tag)
        coef = read_hex(rtl / f"coef_rf_{tag}.hex")
        mask = (1 << WF) - 1
        exp_coef = [(tabs[f"{n}|{b}|{fb}|{nsl}"]["base"][k] << WF) | (tabs[f"{n}|{b}|{fb}|{nsl}"]["dlt"][k] & mask)
                    for n, b in picks for k in range(nseg)]
        rep.eq("rtl: coefficient words equal tables.json (per simulation, all words)", coef, exp_coef, tag)
        vec = read_hex(rtl / f"vectors_rf_{tag}.hex")
        got, exp, seen = [], [], {}
        for x in vec:
            yflat, x = x & ((1 << (mgrp * by)) - 1), x >> (mgrp * by)
            yc, x = sext(x & 255, by), x >> by
            u, x = x & ((1 << ub) - 1), x >> ub
            s, x = x & (nseg - 1), x >> nsl
            f, x = x & mask, x >> WF
            r, x = x & ((1 << WRr) - 1), x >> WRr
            al, ti = x & 1, x >> 1
            yd = [sext((yflat >> (by * i)) & 255, by) for i in range(mgrp)]
            ok_rng = ti < len(picks) and all(-plan.y_amp_data <= y <= plan.y_amp_data for y in yd) and \
                abs(yc) <= plan.y_amp_ck
            rep.cond("rtl: table index and the ranges of the column codes (data [-4, 4], checksum [-3, 3])", ok_rng, tag)
            if not ok_rng:
                continue
            t = tabs["|".join(map(str, (*picks[ti], fb, nsl)))]
            fe = t["base"][s] + ((t["dlt"][s] * u) >> ub)
            re_ = abs((yc << logm) - sum(yd))
            got.append((r, f, al))
            exp.append((re_, fe, int((re_ << fb) > fe)))
            seen.setdefault(ti, []).append((s, u))
        rep.eq("rtl: r_abs, f and alarm of every vector equal the integer model", got, exp, tag)
        per = len(vec) // len(picks)
        rep.cond("rtl: tables in order, equal vector counts, no repeated (segment, fraction)",
                 list(seen) == list(range(len(picks))) and all(len(v) == per == len(set(v)) for v in seen.values()), tag)
        if not smoke:
            rep.cond("rtl: every (segment, fraction) of every table is applied (full run)", per == nseg << ub, tag)
        alarms_mine[tag] = (sum(a for _, _, a in exp), len(vec))
        rep.cond("rtl: vectors of the run are the same as the vectors the log line counts", len(vec) == int(flines[tag][8]), tag)
        with tempfile.TemporaryDirectory() as td:
            shutil.copy(rtl / f"coef_rf_{tag}.hex", Path(td) / "coef_rf.hex")
            shutil.copy(rtl / f"vectors_rf_{tag}.hex", Path(td) / "vectors_rf.hex")
            cc = run(["iverilog", "-g2005", "-o", str(Path(td) / "sim"), f"-DNVEC={len(vec)}", f"-DNTAB={len(picks)}",
                      f"-Ptb_checker_top_rf.NSL={nsl}", f"-Ptb_checker_top_rf.FB={fb}"] + (["-DRF2"] if kind == "rf2" else [])
                     + [str(REPO / "tb" / "E6.3" / "tb_checker_top_rf.v"), str(REPO / "rtl" / "E6.3" / f"checker_top_{kind}.v"),
                        str(REPO / "rtl" / "E6.3" / f"pwl_band_{kind}.v"), str(REPO / "rtl" / "E6" / "drift_checker.v")])
            rs = run(["vvp", "sim"], cwd=td) if cc.returncode == 0 else cc
            mm = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", rs.stdout)
        resim[tag] = (int(mm[1]), int(mm[2])) if mm else None
        rep.eq("rtl: rerun of every simulation: 0 mismatches of all vectors", resim[tag], (0, len(vec)), tag)
        sm = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", (rtl / f"sim_{tag}.txt").read_text())
        rep.eq("rtl: the run's own simulation output equals the rerun", (int(sm[1]), int(sm[2])) if sm else None,
               resim[tag], tag)

    # ---------------- 5: synthesis ----------------
    sdir = run_dir / "synth"
    area = json.loads((run_dir / "area.json").read_text(encoding="utf-8"))
    want_syn = ["checker_top_8_4_nsl5"] + [f"{p}_{k}_fb{fb}_nsl{n}" if p == "pwl_band" else f"{p}_{k}_8_4_fb{fb}_nsl{n}"
                                          for fb in plan.fb_grid for n in NSL_GRID for k in TOP_TAGS_CHECKER
                                          for p in ("checker_top", "pwl_band")]
    rep.eq("synth: yosys logs of the run", sorted(p.stem for p in sdir.glob("*.log")), sorted(want_syn))
    rep.eq("area.json: the variants", sorted(area), sorted(want_syn))
    mine_syn = {}
    for tag in want_syn:
        if not (sdir / f"{tag}.log").exists() or tag not in area:
            continue
        cells, a_um2, nff = parse_yosys((sdir / f"{tag}.log").read_text(encoding="utf-8"))
        a = area[tag]
        rep.eq("synth: cells and flip-flops of every variant equal area.json", (cells, nff), (a["cells"], a["flip_flops"]), tag)
        rep.cmp("synth: area (um2) and GE of every variant equal area.json", [a_um2, a_um2 / GE_UM2],
                [a["area_um2"], a["GE"]], 1e-9, rel=True, where=tag)
        top, files, params = tag_params(tag)
        script = (sdir / f"{tag}.ys").read_text(encoding="utf-8").splitlines()
        rep.eq("synth: script of every variant (files, chparam, top)",
               (short(script[0]), script[1]),
               (short("read_verilog " + " ".join("rtl/" + f for f in files)),
                "chparam " + " ".join(f"-set {k} {v}" for k, v in params.items()) + " " + top), tag)
        slack = None
        if top.startswith("checker_top"):
            sta = sdir / f"sta_{tag}.txt"
            ws, pth = parse_sta(sta.read_text(encoding="utf-8")) if sta.exists() else (None, None)
            rep.cond("synth: OpenSTA report of every checker has a worst slack", ws is not None, tag)
            if ws is not None:
                slack = ws
                rep.cmp("synth: worst slack and Fmax of every checker equal area.json", [ws, 1000.0 / (plan.clock_ns - ws)],
                        [a.get("worst_slack_ns", math.nan), a.get("fmax_mhz", math.nan)], 1e-9, rel=True, where=tag)
                rep.cond("synth: the worst path slack equals the worst slack and its sign matches MET / VIOLATED",
                         pth is not None and abs(float(pth[0]) - ws) < 1e-9 and (pth[1] == "MET") == (ws >= 0), tag)
        else:
            rep.cond("synth: the table alone has no timing entry", "worst_slack_ns" not in a, tag)
        mine_syn[tag] = dict(cells=cells, area=a_um2, ff=nff, slack=slack)
    ctl = "checker_top_8_4_nsl5"
    with tempfile.TemporaryDirectory() as td:
        shutil.copytree(REPO / "rtl", Path(td) / "rtl")
        for f in sorted((REPO / "rtl" / "E6").glob("*.v*")):                  # also under the names without the folder
            shutil.copy(f, Path(td) / "rtl")
        ys = (sdir / f"{ctl}.ys").read_text(encoding="utf-8").splitlines()
        lib = re.search(r"dfflibmap -liberty (\S+)", "\n".join(ys))[1]
        (Path(td) / "synth").mkdir()
        shutil.copy(REPO / lib, Path(td) / lib)
        ys = [("write_verilog -noattr control.v" if s.startswith("write_verilog") else s) for s in ys]
        (Path(td) / "control.ys").write_text("\n".join(ys) + "\n", encoding="utf-8")
        ry = run(["yosys", "-q", "-s", "control.ys", "-l", "control.log"], cwd=td)
        cells, a_um2, nff = parse_yosys((Path(td) / "control.log").read_text(encoding="utf-8")) if ry.returncode == 0 \
            else (None, None, None)
        rep.eq("R0b: control synthesized again: cells equal E6.1 (790)", cells, E6_1_CONTROL["cells"])
        rep.cmp("R0b: control synthesized again: area equals E6.1 (7333.2832 um2)", a_um2 if a_um2 else math.nan,
                E6_1_CONTROL["area_um2"], 1e-4)
        rep.eq("R0b: control synthesized again equals the run's own synthesis", (cells, a_um2),
               (area[ctl]["cells"], area[ctl]["area_um2"]))
        if shutil.which("sta") and ry.returncode == 0:
            (Path(td) / "c.tcl").write_text("\n".join([
                f"read_liberty {lib}", "read_verilog control.v", "link_design checker_top",
                f"create_clock -name clk -period {plan.clock_ns:g} [get_ports clk]",
                "set_input_delay 0 -clock clk [all_inputs]", "set_output_delay 0 -clock clk [all_outputs]",
                "report_worst_slack -max -digits 3", "exit"]) + "\n", encoding="utf-8")
            rs = run(["sta", "c.tcl"], cwd=td)
            ws, _ = parse_sta(rs.stdout + rs.stderr)
            rep.cmp("R0b: control timing again: worst slack equals E6.1 (3.028 ns)", ws if ws is not None else math.nan,
                    E6_1_CONTROL["slack_ns"], 1e-3)
        else:
            rep.note("R0b", "OpenSTA not available: the control's slack is read from the run's report only")
    rep.cmp("R0b: worst slack of the run's control equals E6.1", mine_syn[ctl]["slack"] if ctl in mine_syn else math.nan,
            E6_1_CONTROL["slack_ns"], 1e-3)

    # ---------------- 6: the log ----------------
    def line(pattern):
        hit = [re.match(pattern, s) for s in logl]
        return [h for h in hit if h]

    one = line(r"laws at (\d+) time points")
    rep.eq("log: laws at the time points of the grid", int(one[0][1]) if one else None, len(allt))
    for net in NETWORKS:
        one = line(rf"{net}: rho_w of (\d+) blocks")
        rep.eq("log: blocks per network", int(one[0][1]) if one else None, len(nets_rows[net]), net)
    one = line(r"R0a: rho_w at the decades against E14's records, largest relative difference (\S+)")
    rep.cond("log: R0a below 1e-12 in the run and in this check", bool(one) and float(one[0][1]) <= TOL_RHO_REC
             and r0a <= TOL_RHO_REC, one[0][1] if one else "no R0a line")
    for fb in plan.fb_grid:
        for nsl in NSL_GRID:
            k = f"fb{fb}_nsl{nsl}"
            e_ = np.array([float(r[f"eps_max_{k}"]) for r in rows])
            d_ = max(float(r[f"dfpr_pred_max_{k}"]) for r in rows)
            hit = [re.match(r"tables of (\d+) segments, (\d+) fraction bits: largest error (\S+) \(median (\S+)\), predicted "
                            r"dFPR at most (\S+), blocks above (\S+): (\d+) of (\d+), in range (\w+), negative slopes in "
                            r"(\d+) tables", s) for s in logl]
            m = [h for h in hit if h and int(h[1]) == 1 << nsl and int(h[2]) == fb]
            if not m:
                rep.cond("log: tables lines (error, median, dFPR, blocks above 2 %, in range, negative slopes)", False, k)
                continue
            m = m[0]
            rep.cond("log: tables lines (error, median, dFPR, blocks above 2 %, in range, negative slopes)",
                     close(m[3], e_.max()) and close(m[4], float(np.median(e_))) and close(m[5], d_)
                     and close(m[6], plan.eps_f_target) and int(m[7]) == int((e_ > plan.eps_f_target).sum())
                     and int(m[8]) == len(rows) and m[9] == str(all(r[f"in_range_{k}"] == "True" for r in rows))
                     and int(m[10]) == sum(1 for r in rows if int(r[f"dlt_negative_{k}"]) > 0), k)
    sh = np.array([float(r["shared_table_error_max"]) for r in rows])
    one = line(r"shared table \(E11's rho\) against the block's own band: largest error (\S+), median (\S+)")
    rep.cond("log: shared table line", bool(one) and close(one[0][1], sh.max()) and close(one[0][2], float(np.median(sh))))
    for tag in want_tags:
        if tag in flines and tag in alarms_mine and resim.get(tag):
            m = flines[tag]
            rep.cond("log: F lines (mismatches, vectors, alarms) equal the rerun and the decoded vectors",
                     m[6] == f"{resim[tag][0]} mismatches of {resim[tag][1]} vectors"
                     and (int(m[7]), int(m[8])) == alarms_mine[tag], tag)
    one = line(r"G1: RTL against the integer model: (.*)")
    g1 = dict(re.findall(r"(\w+) (\d+ mismatches of \d+)", one[0][1])) if one else {}
    rep.eq("log: G1 line equals the reruns", g1, {t: f"{v[0]} mismatches of {v[1]}" for t, v in resim.items() if v})
    for fb in plan.fb_grid:
        e5 = max(float(r[f"eps_max_fb{fb}_nsl5"]) for r in rows)
        one = line(rf"G2 \({fb} fraction bits\): 32-segment tables within (\S+) on every block: (\w+) \(largest (\S+)\)")
        rep.cond("log: G2 lines", bool(one) and close(one[0][1], plan.eps_f_target) and one[0][2] == str(e5 <= plan.eps_f_target)
                 and close(one[0][3], e5), f"FB {fb}")
    one = line(r"R0b: control equals E6.1 \((\d+) cells, (\S+) um2, slack (\S+) ns\): (\w+)")
    c_ = mine_syn.get(ctl)
    rep.cond("log: R0b line", bool(one) and c_ is not None and int(one[0][1]) == 790 and close(one[0][2], 7333.2832)
             and close(one[0][3], 3.028) and one[0][4] == str(c_["cells"] == 790 and abs(c_["area"] - 7333.2832) < 0.01
                                                              and abs((c_["slack"] or 1e9) - 3.028) < 0.001))
    for tag, v in mine_syn.items():
        one = line(rf"S {tag}: cells (\d+), area (\S+) um2, (\S+) GE, flip-flops (\d+)(?:, worst slack (\S+) ns, Fmax (\S+) MHz)?$")
        ok = bool(one) and int(one[0][1]) == v["cells"] and close(one[0][2], v["area"]) and close(one[0][3], v["area"] / GE_UM2) \
            and int(one[0][4]) == v["ff"] and (one[0][5] is None) == (v["slack"] is None)
        if ok and v["slack"] is not None:
            ok = close(one[0][5], v["slack"]) and close(one[0][6], 1000.0 / (plan.clock_ns - v["slack"]))
        rep.cond("log: S lines (cells, area, GE, flip-flops, worst slack, Fmax)", ok, tag)
    ngrp = e14.tile // e14.m
    for fb in plan.fb_grid:
        for nsl in NSL_GRID:
            for kind in TOP_TAGS_CHECKER:
                a_, t_ = mine_syn.get(f"checker_top_{kind}_8_4_fb{fb}_nsl{nsl}"), mine_syn.get(f"pwl_band_{kind}_fb{fb}_nsl{nsl}")
                one = line(rf"{kind}, {1 << nsl} segments, {fb} fraction bits: checker with the writable table (\S+) GE \((\S+) GE "
                           r"against the control\); the table alone (\S+) GE, (\S+) GE per group when the (\d+) groups")
                ok = bool(one) and a_ is not None and t_ is not None and ctl in mine_syn
                if ok:
                    ga, gt, gc = a_["area"] / GE_UM2, t_["area"] / GE_UM2, mine_syn[ctl]["area"] / GE_UM2
                    ok = close(one[0][1], ga) and close(one[0][2], ga - gc) and close(one[0][3], gt) \
                        and close(one[0][4], gt / ngrp) and int(one[0][5]) == ngrp
                rep.cond("log: per-table lines (GE of the checker, against the control, table alone, per group)", ok,
                         f"{kind} FB {fb} NSL {nsl}")
    rep.cond("log: the run started with the smoke flag of config.json and finished",
             any(f"smoke={smoke}" in s for s in logl[:1]) and any(s.startswith(f"E6.3 run {stamp} finished") for s in logl))

    out, bad = rep.lines()
    ok = bad == 0
    text = [f"# E6.3 independent check of {run_dir.relative_to(REPO) if run_dir.is_relative_to(REPO) else run_dir.name}"
            f" ({'smoke run' if smoke else 'full run'}; {len(mine_rho)} of {len(rows)} blocks rebuilt from rho_w)", "#"]
    text += out + [f"R3 independent check: {'PASS' if ok else 'FAIL'}"]
    (run_dir / "independent_check.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
