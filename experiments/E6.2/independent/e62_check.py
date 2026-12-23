#!/usr/bin/env python3
"""Independent check of an E6.2 run (the bit-true false-alarm backtest of E6 at ensemble scale).

Usage, from the project root:

    python3 -B experiments/E6.2/independent/e62_check.py --run results/E6.2/<runstamp>
        [--arrays all | --arrays N] [--e31 results/E3.1/20261220_0404]

The check is written from experiments/E6.2/E6_2_protocol.md and the frozen plan
(E6_2_config, E6_config, E3_1_config, E3_config, E1_config) alone; the
experiment code (E6_2_bittrue_scale.py) is not read or imported. It uses the
pieces the protocol keeps unchanged: E3.1's build_array, model.r_moments and
model.sigma_digitized, the readout of encodings and checksum, and the
helpers alarm_of, pwl_eval_int, seg_u_of_L and LMAX of E6_checker_flow. It

  1. checks the plan: the frozen parameters against the protocol, and the
     sizes the run records in config.json;
  2. rebuilds the calibration from the E3.1 calibration arrays (branches
     15/16): theta0, the full scale FS, the LSBs q_b, theta0_code(b), the
     sigma(L) interpolant, the PWL coefficients of the 8-bit band, whether
     they fit the register widths, how many differ from rtl/E6/pwl_case.vh, and
     the band error curve on 481 points of L; compares design.json and
     band_error.csv;
  3. rebuilds the evaluation arrays (branches 25/26; all of them by default)
     and recomputes per array and t the float counts (per group), the
     bit-true counts at 6, 8 and 10 bits, the control counts and the
     clipped codes, against records/counts.npz, exactly;
  4. regenerates the bootstrap weights and compares them with the stored
     ones; recomputes the pooled rates, their percentile intervals, the
     paired differences bit-true minus float with their intervals, the
     clipped shares, the thresholds f_int and the control rows of
     fpr_bittrue.csv;
  5. recomputes the gate of E6 and compares it, the calibration line and the
     per-row lines of the run's log; R0 (full run): theta0 and the float band
     counts per array, group and t against E3.1's record;
  6. compares the input hashes recorded in config.json with the current files.

Coverage: with the default every evaluation array is rebuilt (a few minutes
for a full run on one core). With --arrays N only the first N are rebuilt;
the counts of the others then enter through exact relations only (the
pooled rates and intervals recomputed from the stored counts, the float
counts as the sum of the stored group counts, and R0 against E3.1 for the
float counts).

One line per check (ok / MISMATCH, with numbers) goes to stdout and to
<run>/independent_check.txt; paths are written relative to the project root.
Exit code 0 on PASS, 1 otherwise.

Readings of the protocol where it leaves a choice:

  * Outputs: y = s(t) (X @ M(t)) with M the direct-readout matrix of
    encodings.effective_matrix and s(t) = 1 / (t/t0)^(-nu_ref) of the
    array's ratio reference cell, in float64 (no float32 rounding of y; the
    run's FS agrees with this reading and not with E6's float32 pools).
    r is the float32-rounded checksum residual of the direct readout
    (E3.1's); the float statistic is |s r|.
  * FS = 2 max |s y| at t0 over every calibration array, inference and
    logical column (data and checksum); q_b = FS / 2^b.
  * Codes: np.round (half to even) of s y / q_b, clipped to
    [-2^(b-1), 2^(b-1) - 1]; RTL residual |(code_ck << log2 m) -
    c sum_j code_j| with c = 1, log2 m = 4. A code counts as clipped when it
    lies at either end of the range after the clip (saturated, including a
    value that rounds exactly to the end), over every logical column and
    inference; the clipped share is these codes over n_eval N (C + K). The
    stricter reading (codes the clip changed) is printed as a note.
  * theta0 and theta0_code(b): np.quantile (linear) at 1 - FPR0 of |s r|,
    respectively the RTL residual, at t0, pooled over every calibration
    array, inference and group.
  * sigma(L): model.r_moments of the slice (ratio readout) on
    np.linspace(0, LMAX, 49), interpolated with np.interp; rho_dig(b, L) =
    sigma_digitized(sigma(L), q_b, m) / sigma_digitized(sigma(0), q_b, m).
    The float band uses r_moments at each t directly: theta0 (sd(t)/sd(0)).
  * PWL at 8 bits: f_exact(L) = theta0_code(8) rho_dig(8, L) 2^f, f = 3;
    nodes np.linspace(0, LMAX, 33); base = np.round(f_exact(node_k)),
    dlt = np.round(f_exact(node_k+1)) - base; the threshold at t is
    pwl_eval_int(base, dlt, seg_u_of_L(ln t, 5, 8)). At 6 and 10 bits the
    register value round(theta0_code(b) rho_dig(b, L) 2^f); control
    round(theta0_code(8) sigma(L)/sigma(0) 2^f) with the same interpolant.
  * Register widths: WR = by_main + log2 m + 2 + f = 17 bits; the
    coefficients fit when base < 2^WR and 0 <= dlt < 2^(WR - 1) (E6's).
  * Differing from rtl/E6/pwl_case.vh: the number of the 64 values (base and
    dlt of the case entries 0 ... 31) that differ; the default entry is not
    counted.
  * Band error: |f_hw - f_exact| / f_exact on np.linspace(0, LMAX, 481).
  * Alarms: float |s r| > theta0 rho(t), strictly; bit-true and control by
    alarm_of ((residual << f) > threshold). Counts per array and t are
    summed over inferences and groups.
  * Bootstrap: one generator SeedSequence([20260821, 62]); replicate b's
    weights are bincount(integers(0, n_eval, n_eval)), drawn replicate after
    replicate and shared by every rule, bit width and t; replicate rate =
    (w . counts) / (sum(w) N K); the paired difference uses the per-array
    differences of the counts in the same way; intervals np.percentile at
    2.5 and 97.5 (linear). Compared to a relative 1e-12.
  * Gate of E6: the largest |pooled bit-true - pooled float| over b in
    (8, 10) and every t, against 0.005; printed on a 'gate' line. Its
    agreement with the gate line of the run's log (value to its printed
    precision and verdict) is a check, so a gate that fails here and in the
    log alike does not by itself fail the check.
  * R0 (full run only): theta0 equal to E3.1's, and the stored float counts
    per array, group and t equal to E3.1's cnt of b_s0.02_m16_c1_ratio for
    the first n_eval arrays. In a smoke run the sizes come from config.json
    (n_cal, n_eval, n_mvm) and R0 is listed as a note.
  * Log: the calibration line, one line per (b, t), the gate line and the
    last R0 line of logs/E6.2/E6.2_<runstamp>.log must agree with the outputs and
    the recomputation to their printed precision.
  * Input hashes: every file whose sha256 config.json records (except this
    checker, which may postdate the run) must still have that hash.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

from pcm_drift import checksum, encodings, model  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E6_config import E6Config  # noqa: E402
from E6_2_config import E62Config  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E3_1_backtest_scale import build_array  # noqa: E402
from E6_checker_flow import LMAX, alarm_of, pwl_eval_int, seg_u_of_L  # noqa: E402

SEED_BASE = 20260821
E31_RECORD = "results/E3.1/20261220_0404"
SELF = "experiments/E6.2/independent/e62_check.py"
FPR_FIELDS = ["by", "t_rel", "mode", "f_int", "fpr_bittrue", "fpr_bittrue_lo", "fpr_bittrue_hi",
              "fpr_float_ref", "fpr_float_lo", "fpr_float_hi", "diff", "diff_lo", "diff_hi",
              "clipped_code_share", "f_int_wrong_rho", "fpr_wrong_rho", "fpr_wrong_rho_lo", "fpr_wrong_rho_hi"]
BAND_FIELDS = ["L", "t_rel", "f_exact", "f_hw", "eps_f"]


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


class Report:
    def __init__(self):
        self.lines = []
        self.n_bad = 0
        self.n_ok = 0
        self.gates_failed = []

    def head(self, text):
        self.lines.append(text)
        print(text, flush=True)

    def check(self, name, detail, ok):
        line = f"  {name:<60s} {detail}  {'ok' if ok else 'MISMATCH'}"
        self.n_ok += bool(ok)
        self.n_bad += not ok
        self.lines.append(line)
        print(line, flush=True)
        return ok

    def note(self, name, detail):
        line = f"  {name:<60s} {detail}  note"
        self.lines.append(line)
        print(line, flush=True)

    def gate(self, name, detail, passed):
        line = f"  {name:<60s} {detail}  gate {'PASS' if passed else 'FAIL'}"
        if not passed:
            self.gates_failed.append(name)
        self.lines.append(line)
        print(line, flush=True)


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def fnum(s):
    s = (s or "").strip()
    return None if s == "" else float(s)


def rel_diff(a, b, floor=1e-300):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)
    d = np.where(np.isnan(d), np.inf, d)
    return float(d.max()) if d.size else 0.0


def close(a, b, rtol, atol=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return False
    with np.errstate(invalid="ignore"):
        ok = np.abs(a - b) <= atol + rtol * np.maximum(np.abs(a), np.abs(b))
    return bool(np.all(np.isfinite(a) & np.isfinite(b) & ok))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# the digitized checker of the protocol
# ---------------------------------------------------------------------------


def outputs(state, layout, X, t, cfg):
    """(s y, |s r| with r rounded to float32) of one array at t."""
    M, _ = encodings.effective_matrix(state, layout, float(t), False, cfg)
    P = X @ M
    s = 1.0 / float(np.power(float(t), -float(state.ref_ratio.nu)))
    r = checksum.residuals(P, layout).astype(np.float32).astype(np.float64)
    return s * P, np.abs(s * r)


def codes_of(sy, q, b):
    """ADC codes, the number of codes at either end of the range, and the number the clip changed."""
    lo, hi = -(1 << (b - 1)), (1 << (b - 1)) - 1
    raw = np.round(sy / q)
    n_limit = int(np.count_nonzero((raw <= lo) | (raw >= hi)))
    n_changed = int(np.count_nonzero((raw < lo) | (raw > hi)))
    return np.clip(raw, lo, hi).astype(np.int64), n_limit, n_changed


def rtl_residual(codes, C, K, m, c):
    logm = int(round(np.log2(m)))
    N = codes.shape[0]
    return np.abs((codes[:, C:C + K] << logm) - c * codes[:, :C].reshape(N, K, m).sum(axis=2))


def parse_pwl_case(path, nseg):
    base, dlt = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        mm = re.search(r"(\d+)'d(\d+):\s*begin\s*base\s*=\s*\d+'d(\d+);\s*dlt\s*=\s*\d+'d(\d+);", line)
        if mm:
            k = int(mm.group(2))
            base[k], dlt[k] = int(mm.group(3)), int(mm.group(4))
    if sorted(base) != list(range(nseg)):
        return None, None
    return np.array([base[k] for k in range(nseg)]), np.array([dlt[k] for k in range(nseg)])


def boot_weights(n_boot, A):
    rng = np.random.default_rng(np.random.SeedSequence([SEED_BASE, 62]))
    W = np.empty((n_boot, A), np.int64)
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, A, A), minlength=A)
    return W


def interval(W, per_array, denom, level):
    """Percentile interval of (w . x) / (sum(w) denom) over the replicates, per column of x."""
    Wf = W.astype(np.float64)
    rep = (Wf @ per_array.astype(np.float64)) / (Wf.sum(axis=1)[:, None] * denom)
    lo = np.percentile(rep, 100 * (1 - level) / 2, axis=0)
    hi = np.percentile(rep, 100 * (1 + level) / 2, axis=0)
    return lo, hi


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="results/E6.2/<runstamp>")
    ap.add_argument("--arrays", default="all", help="evaluation arrays rebuilt: 'all' or N")
    ap.add_argument("--e31", default=E31_RECORD, help="E3.1 record for R0")
    args = ap.parse_args()
    run = Path(args.run)
    run = (run if run.is_absolute() else Path.cwd() / run).resolve()
    e31_dir = Path(args.e31)
    e31_dir = (e31_dir if e31_dir.is_absolute() else ROOT / e31_dir).resolve()

    cfg, e3, e31, e6, e62 = E1Config(), E3Config(), E31Config(), E6Config(), E62Config()
    p = physics_params(cfg)
    rep = Report()
    rep.head(f"R3 independent check of E6.2 run {run.name} ({rel(run)})")
    rep.head("written from experiments/E6.2/E6_2_protocol.md and the frozen plan; the experiment code is not used")

    # ---------------- plan
    rep.head("")
    rep.head("[plan]")
    rep.check("E6_2_config: n_cal, n_eval, bootstrap branch, replicates, level",
              f"{e62.n_cal}, {e62.n_eval}, {e62.branch_bootstrap}, {e62.n_boot}, {e62.ci_level:g}",
              (e62.n_cal, e62.n_eval, e62.branch_bootstrap, e62.n_boot, e62.ci_level) == (500, 500, 62, 2000, 0.95))
    rep.check("E6_config: slice sigma_nu, m, c; bit widths; main",
              f"{e6.sigma_nu:g}, {e6.m}, {e6.c}; {list(e6.by_grid)}; {e6.by_main}",
              (e6.sigma_nu, e6.m, e6.c, tuple(e6.by_grid), e6.by_main) == (0.02, 16, 1, (6, 8, 10), 8))
    rep.check("E6_config: PWL 2^5 segments, 8 interpolation bits, f = 3",
              f"{e6.n_seg_log}, {e6.u_bits}, {e6.f_frac_bits}",
              (e6.n_seg_log, e6.u_bits, e6.f_frac_bits) == (5, 8, 3))
    rep.check("E6_config: FPR0, gate 0.005 at b in (8, 10)",
              f"{e6.fpr0:g}, {e6.tol_fpr_abs:g}, {list(e6.gate_by)}",
              e6.fpr0 == 0.01 and e6.tol_fpr_abs == 0.005 and tuple(e6.gate_by) == (8, 10))
    rep.check("E3_config: t/t0 = 10^0 ... 10^8, seed base",
              f"{len(e3.t_rel_grid)} points, {e3.seed_base}",
              list(e3.t_rel_grid) == [10.0 ** k for k in range(9)] and e3.seed_base == SEED_BASE)
    rep.check("E3_1_config: N, branches (cal 15/16, eval 25/26)",
              f"{e31.n_mvm}, {e31.branch_cal_device}/{e31.branch_cal_inputs}, "
              f"{e31.branch_eval_device}/{e31.branch_eval_inputs}",
              e31.n_mvm == 2000 and (e31.branch_cal_device, e31.branch_cal_inputs, e31.branch_eval_device,
                                     e31.branch_eval_inputs) == (15, 16, 25, 26))
    rep.check("E1_config: R = C = 128", f"{cfg.R}, {cfg.C}", cfg.R == 128 and cfg.C == 128)
    conf_path = run / "config.json"
    if not conf_path.exists():
        rep.check("config.json present", rel(conf_path), False)
        return finish(rep, run)
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    smoke = bool(conf.get("cli_args", {}).get("smoke", False))
    rep.check("config.json: config = E6_2_config, e6 = E6_config", "all fields",
              conf.get("config") == json.loads(json.dumps(dataclasses.asdict(e62)))
              and conf.get("e6") == json.loads(json.dumps(dataclasses.asdict(e6))))
    n_cal, A, N = int(conf.get("n_cal", -1)), int(conf.get("n_eval", -1)), int(conf.get("n_mvm", -1))
    if smoke:
        rep.note("smoke run: reduced sizes", f"n_cal {n_cal}, n_eval {A}, N {N}")
    else:
        rep.check("config.json: n_cal, n_eval, N as the protocol", f"{n_cal}, {A}, {N}",
                  (n_cal, A, N) == (e62.n_cal, e62.n_eval, e31.n_mvm))
    if min(n_cal, A, N) <= 0:
        rep.check("sizes readable from config.json", f"{n_cal}, {A}, {N}", False)
        return finish(rep, run)

    # ---------------- files
    rep.head("")
    rep.head("[files]")
    paths = {k: run / k for k in ("design.json", "fpr_bittrue.csv", "band_error.csv", "records/counts.npz")}
    present = all(v.exists() for v in paths.values())
    rep.check("design.json, fpr_bittrue.csv, band_error.csv, records/counts.npz", "present", present)
    if not present:
        return finish(rep, run)
    des = json.loads(paths["design.json"].read_text(encoding="utf-8"))
    with open(paths["fpr_bittrue.csv"], newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        fpr_fields, fpr_rows = rd.fieldnames, list(rd)
    with open(paths["band_error.csv"], newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        be_fields, be_rows = rd.fieldnames, list(rd)
    rec = np.load(paths["records/counts.npz"], allow_pickle=False)
    by_grid = list(e6.by_grid)
    t_grid = list(e3.t_rel_grid)
    T = len(t_grid)
    m, c, fb = e6.m, e6.c, e6.f_frac_bits
    C = cfg.C
    K = C // m
    rep.check("fpr_bittrue.csv columns", ", ".join(fpr_fields or []), fpr_fields == FPR_FIELDS)
    rep.check("band_error.csv columns", ", ".join(be_fields or []), be_fields == BAND_FIELDS)
    fr = {}
    for r in fpr_rows:
        try:
            fr[(int(float(r["by"])), float(r["t_rel"]))] = r
        except (KeyError, ValueError, TypeError):
            pass
    want = {(b, t) for b in by_grid for t in t_grid}
    rep.check("fpr_bittrue.csv: one row per (b, t)", f"{len(fpr_rows)} rows, {len(want)} expected",
              len(fpr_rows) == len(want) and set(fr) == want)
    need = {"t_rel", "cnt_float", "cnt_float_groups", "cnt_wrong_rho", "weights"} | \
        {f"cnt_bittrue_{b}" for b in by_grid} | {f"clipped_{b}" for b in by_grid}
    rep.check("records/counts.npz: arrays present", f"{len(rec.files)} arrays, missing {sorted(need - set(rec.files))}",
              need <= set(rec.files))
    if set(fr) != want or not need <= set(rec.files) or fpr_fields != FPR_FIELDS:
        return finish(rep, run)
    shapes = all(rec[k].shape == (A, T) for k in ["cnt_float", "cnt_wrong_rho"] + [f"cnt_bittrue_{b}" for b in by_grid]
                 + [f"clipped_{b}" for b in by_grid]) and rec["cnt_float_groups"].shape == (A, T, K) \
        and rec["weights"].shape == (e62.n_boot if not smoke else rec["weights"].shape[0], A)
    rep.check("records: counts (arrays, t), groups (arrays, t, K), weights (replicates, arrays)",
              f"{rec['cnt_float'].shape}, {rec['cnt_float_groups'].shape}, {rec['weights'].shape}; "
              f"t_rel = E3's grid {list(rec['t_rel']) == t_grid}",
              shapes and list(rec["t_rel"]) == t_grid)
    if not shapes:
        return finish(rep, run)
    n_boot = int(rec["weights"].shape[0])
    if smoke:
        rep.note("smoke run: bootstrap replicates", f"{n_boot}")

    # ---------------- calibration
    rep.head("")
    rep.head(f"[calibration] {n_cal} calibration arrays, N {N}")
    # two passes over the calibration arrays: FS must be known before any code is formed
    stat0, rabs0 = [], {b: [] for b in by_grid}
    y_max = 0.0
    for a in range(n_cal):
        state, layout, X = build_array("b", e6.sigma_nu, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs,
                                       cfg, e3, N)
        sy, st = outputs(state, layout, X, 1.0, cfg)
        stat0.append(st.ravel())
        y_max = max(y_max, float(np.abs(sy).max()))
    theta0 = float(np.quantile(np.concatenate(stat0), 1.0 - e6.fpr0))
    del stat0
    FS = 2.0 * y_max
    q = {b: FS / (2 ** b) for b in by_grid}
    for a in range(n_cal):
        state, layout, X = build_array("b", e6.sigma_nu, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs,
                                       cfg, e3, N)
        sy, _ = outputs(state, layout, X, 1.0, cfg)
        for b in by_grid:
            cd, _, _ = codes_of(sy, q[b], b)
            rabs0[b].append(rtl_residual(cd, C, K, m, c).ravel().astype(np.int32))
    theta0_code = {b: float(np.quantile(np.concatenate(rabs0[b]), 1.0 - e6.fpr0)) for b in by_grid}
    del rabs0
    rep.check("theta0: 99 % of |s r| at t0 (calibration arrays)", f"{theta0!r}; design.json {des.get('theta0')!r}",
              des.get("theta0") == theta0)
    rep.check("FS = 2 max |s y| at t0", f"{FS!r}; design.json {des.get('FS')!r}", des.get("FS") == FS)
    dq = des.get("q", {}) or {}
    rep.check("q_b = FS / 2^b", ", ".join(f"{b}: {q[b]:.8g}" for b in by_grid),
              all(dq.get(str(b)) == q[b] for b in by_grid))
    dtc = des.get("theta0_code", {}) or {}
    rep.check("theta0_code(b): 99 % of the RTL residual at t0", f"{theta0_code}; design.json {dtc}",
              all(dtc.get(str(b)) == theta0_code[b] for b in by_grid))

    # bands
    nsl, ub = e6.n_seg_log, e6.u_bits
    nseg = 1 << nsl
    logm = int(round(np.log2(m)))
    WR = e6.by_main + logm + 2 + fb
    Lgrid = np.linspace(0.0, LMAX, 49)
    sd_grid = np.array([model.r_moments("b", m, float(L), e6.sigma_nu, p, True, lam_scale=c)[1] for L in Lgrid])

    def sd_an(L):
        return float(np.interp(L, Lgrid, sd_grid))

    sd0_an = sd_an(0.0)

    def rho_dig(b, L):
        return model.sigma_digitized(sd_an(L), q[b], m) / model.sigma_digitized(sd0_an, q[b], m)

    def f_exact(L):
        return theta0_code[e6.by_main] * rho_dig(e6.by_main, L) * (1 << fb)

    nodes = np.linspace(0.0, LMAX, nseg + 1)
    base = np.round([f_exact(L) for L in nodes[:-1]]).astype(np.int64)
    ends = np.round([f_exact(L) for L in nodes[1:]]).astype(np.int64)
    dlt = ends - base
    fits = bool(base.max() < 2 ** WR and dlt.max() < 2 ** (WR - 1) and dlt.min() >= 0)
    rep.check("PWL coefficients (32 segments, base and end rounded)",
              f"base {int(base[0])} ... {int(base[-1])}, dlt {int(dlt.min())} ... {int(dlt.max())}",
              des.get("base") == base.tolist() and des.get("dlt") == dlt.tolist())
    rep.check("register widths: n_seg, u_bits, f, WR; coefficients fit",
              f"{nseg}, {ub}, {fb}, {WR}; fit {fits}; design.json {des.get('coefficients_in_range')}",
              (des.get("n_seg"), des.get("u_bits"), des.get("f_frac_bits"), des.get("WR")) == (nseg, ub, fb, WR)
              and des.get("coefficients_in_range") is fits)
    rb, rd_ = parse_pwl_case(ROOT / "rtl" / "E6" / "pwl_case.vh", nseg)
    if rb is None:
        rep.check("rtl/E6/pwl_case.vh readable (case entries 0 ... 31)", "rtl/E6/pwl_case.vh", False)
    else:
        n_diff = int(np.sum(rb != base) + np.sum(rd_ != dlt))
        rep.check("coefficient values differing from rtl/E6/pwl_case.vh",
                  f"{n_diff} of {2 * nseg}; design.json {des.get('coefficients_differing_from_rtl')}",
                  des.get("coefficients_differing_from_rtl") == n_diff)
    Ld = np.linspace(0.0, LMAX, 481)
    segd, ud = seg_u_of_L(Ld, nsl, ub)
    f_hw = pwl_eval_int(base, dlt, segd, ud, ub).astype(float)
    f_ex = np.array([f_exact(L) for L in Ld])
    eps = np.abs(f_hw - f_ex) / f_ex
    be = np.array([[float(r[k]) for k in BAND_FIELDS] for r in be_rows]) if len(be_rows) == len(Ld) else None
    ok_be = be is not None and close(be[:, 0], Ld, 1e-15, 1e-300) and close(be[:, 1], np.exp(Ld), 1e-14) \
        and close(be[:, 2], f_ex, 1e-12) and np.array_equal(be[:, 3], f_hw) and close(be[:, 4], eps, 1e-9, 1e-15)
    rep.check("band error curve on 481 points of L (band_error.csv)",
              f"{len(be_rows)} rows; max eps {eps.max():.6f}; max rel diff f_exact "
              f"{rel_diff(be[:, 2], f_ex) if be is not None else float('inf'):.1e}", ok_be)
    rep.check("eps_max of design.json", f"{float(eps.max())!r} vs {des.get('eps_max')!r}",
              des.get("eps_max") is not None and close([des["eps_max"]], [eps.max()], 1e-12))

    # thresholds per (b, t)
    f_float = np.empty(T)
    _, sd0 = model.r_moments("b", m, 0.0, e6.sigma_nu, p, True, lam_scale=c)
    f_int = {b: np.empty(T, np.int64) for b in by_grid}
    f_wrong = np.empty(T, np.int64)
    for ti, t in enumerate(t_grid):
        L = float(np.log(t))
        f_float[ti] = theta0 * (model.r_moments("b", m, L, e6.sigma_nu, p, True, lam_scale=c)[1] / sd0)
        for b in by_grid:
            if b == e6.by_main:
                seg, u = seg_u_of_L(np.array([L]), nsl, ub)
                f_int[b][ti] = int(pwl_eval_int(base, dlt, seg, u, ub)[0])
            else:
                f_int[b][ti] = int(round(theta0_code[b] * rho_dig(b, L) * (1 << fb)))
        f_wrong[ti] = int(round(theta0_code[e6.by_main] * (sd_an(L) / sd0_an) * (1 << fb)))
    fi_run = {b: [int(float(fr[(b, t)]["f_int"])) for t in t_grid] for b in by_grid}
    modes = {b: {fr[(b, t)]["mode"] for t in t_grid} for b in by_grid}
    rep.check("thresholds f_int per (b, t): PWL at 8 bits, register at 6 and 10",
              "; ".join(f"{b}: {int(f_int[b][0])} ... {int(f_int[b][-1])}" for b in by_grid),
              all(fi_run[b] == f_int[b].tolist() for b in by_grid)
              and all(modes[b] == {"pwl" if b == e6.by_main else "register"} for b in by_grid))
    fw_run = [fr[(e6.by_main, t)]["f_int_wrong_rho"] for t in t_grid]
    rep.check("control threshold (analog law after the ADC, 8 bits)",
              f"{int(f_wrong[0])} ... {int(f_wrong[-1])}",
              [int(float(v)) if v.strip() else None for v in fw_run] == f_wrong.tolist()
              and all(fr[(b, t)]["f_int_wrong_rho"].strip() == "" for b in by_grid if b != e6.by_main
                      for t in t_grid))

    # ---------------- evaluation arrays
    n_reb = A if str(args.arrays).lower() == "all" else min(int(args.arrays), A)
    rep.head("")
    rep.head(f"[evaluation] {A} evaluation arrays, {n_reb} rebuilt, {T} times, K {K}")
    own = {"cnt_float_groups": np.zeros((n_reb, T, K), np.int64), "cnt_wrong_rho": np.zeros((n_reb, T), np.int64)}
    changed = {b: 0 for b in by_grid}
    for b in by_grid:
        own[f"cnt_bittrue_{b}"] = np.zeros((n_reb, T), np.int64)
        own[f"clipped_{b}"] = np.zeros((n_reb, T), np.int64)
    for a in range(n_reb):
        state, layout, X = build_array("b", e6.sigma_nu, m, c, a, e31.branch_eval_device, e31.branch_eval_inputs,
                                       cfg, e3, N)
        for ti, t in enumerate(t_grid):
            sy, st = outputs(state, layout, X, t, cfg)
            own["cnt_float_groups"][a, ti] = (st > f_float[ti]).sum(axis=0)
            for b in by_grid:
                cd, ncl, nch = codes_of(sy, q[b], b)
                rr = rtl_residual(cd, C, K, m, c)
                own[f"clipped_{b}"][a, ti] = ncl
                changed[b] += nch
                own[f"cnt_bittrue_{b}"][a, ti] = int(alarm_of(rr, int(f_int[b][ti]), fb).sum())
                if b == e6.by_main:
                    own["cnt_wrong_rho"][a, ti] = int(alarm_of(rr, int(f_wrong[ti]), fb).sum())
    for key in ["cnt_float_groups"] + [f"cnt_bittrue_{b}" for b in by_grid] + ["cnt_wrong_rho"] + \
            [f"clipped_{b}" for b in by_grid]:
        d = rec[key][:n_reb] != own[key]
        rep.check(f"{key}: arrays 0 ... {n_reb - 1} (rebuilt)",
                  f"{d.size} values, {int(d.sum())} differ; sum here {int(own[key].sum())}, "
                  f"stored {int(rec[key][:n_reb].sum())}", not d.any())
    rep.note("codes the clip changed (stricter reading of 'clipped')",
             "; ".join(f"{b} bits: {changed[b]} of {n_reb * T * N * (C + K)} "
                       f"(at a range end {int(own[f'clipped_{b}'].sum())})" for b in by_grid))
    rep.check("cnt_float = stored group counts summed (all arrays)",
              f"{rec['cnt_float'].size} values",
              bool(np.array_equal(rec["cnt_float"], rec["cnt_float_groups"].sum(axis=2))))
    lim = {"cnt_float": N * K, "cnt_wrong_rho": N * K, **{f"cnt_bittrue_{b}": N * K for b in by_grid},
           **{f"clipped_{b}": N * (C + K) for b in by_grid}}
    rep.check("stored counts within [0, N K] (clipped within [0, N (C + K)])", "all arrays",
              all(bool(np.all((rec[k] >= 0) & (rec[k] <= v))) for k, v in lim.items()))

    # ---------------- rates and intervals
    rep.head("")
    rep.head(f"[rates] {n_boot} bootstrap replicates")
    W = boot_weights(n_boot, A)
    rep.check("bootstrap weights regenerated = stored", f"{W.shape}, sums {sorted(set(W.sum(axis=1).tolist()))}",
              bool(np.array_equal(W, rec["weights"].astype(np.int64))))
    nk = float(N * K)
    cf = rec["cnt_float"]
    fpr_float = cf.sum(axis=0) / (A * nk)
    lo_f, hi_f = interval(W, cf, nk, e62.ci_level)
    for b in by_grid:
        rows = [fr[(b, t)] for t in t_grid]
        cb = rec[f"cnt_bittrue_{b}"]
        fpr_b = cb.sum(axis=0) / (A * nk)
        lo_b, hi_b = interval(W, cb, nk, e62.ci_level)
        dd = cb - cf
        diff = fpr_b - fpr_float
        lo_d, hi_d = interval(W, dd, nk, e62.ci_level)
        clip_share = rec[f"clipped_{b}"].sum(axis=0) / (A * N * (C + K))
        col = lambda k: np.array([float(r[k]) for r in rows])   # noqa: E731
        rep.check(f"b {b}: bit-true rate and interval",
                  f"{fpr_b.min():.5f} ... {fpr_b.max():.5f}; max rel diff {rel_diff(col('fpr_bittrue'), fpr_b, 1e-12):.1e}"
                  f" / {rel_diff(col('fpr_bittrue_lo'), lo_b, 1e-12):.1e} / {rel_diff(col('fpr_bittrue_hi'), hi_b, 1e-12):.1e}",
                  close(col("fpr_bittrue"), fpr_b, 1e-13, 1e-16) and close(col("fpr_bittrue_lo"), lo_b, 1e-12, 1e-15)
                  and close(col("fpr_bittrue_hi"), hi_b, 1e-12, 1e-15))
        rep.check(f"b {b}: float rate and interval",
                  f"{fpr_float.min():.5f} ... {fpr_float.max():.5f}; max rel diff "
                  f"{rel_diff(col('fpr_float_ref'), fpr_float, 1e-12):.1e}",
                  close(col("fpr_float_ref"), fpr_float, 1e-13, 1e-16) and close(col("fpr_float_lo"), lo_f, 1e-12, 1e-15)
                  and close(col("fpr_float_hi"), hi_f, 1e-12, 1e-15))
        rep.check(f"b {b}: paired difference bit-true - float and interval",
                  f"{diff.min():+.5f} ... {diff.max():+.5f}; max |diff| {float(np.abs(col('diff') - diff).max()):.1e}",
                  close(col("diff"), diff, 1e-12, 1e-15) and close(col("diff_lo"), lo_d, 1e-12, 1e-15)
                  and close(col("diff_hi"), hi_d, 1e-12, 1e-15))
        rep.check(f"b {b}: clipped code share", f"{clip_share.max():.3e} at most",
                  close(col("clipped_code_share"), clip_share, 1e-13, 1e-18))
        if b == e6.by_main:
            cw = rec["cnt_wrong_rho"]
            fpr_w = cw.sum(axis=0) / (A * nk)
            lo_w, hi_w = interval(W, cw, nk, e62.ci_level)
            rep.check(f"b {b}: control rate and interval (analog law after the ADC)",
                      f"{fpr_w.min():.5f} ... {fpr_w.max():.5f}",
                      close(col("fpr_wrong_rho"), fpr_w, 1e-13, 1e-16) and close(col("fpr_wrong_rho_lo"), lo_w, 1e-12, 1e-15)
                      and close(col("fpr_wrong_rho_hi"), hi_w, 1e-12, 1e-15))
        else:
            rep.check(f"b {b}: no control columns", f"{len(rows)} rows",
                      all(r[k].strip() == "" for r in rows for k in ("fpr_wrong_rho", "fpr_wrong_rho_lo",
                                                                    "fpr_wrong_rho_hi")))

    # gate
    gmax, gwhere = 0.0, None
    for b in e6.gate_by:
        d = np.abs(rec[f"cnt_bittrue_{b}"].sum(axis=0) / (A * nk) - fpr_float)
        i = int(np.argmax(d))
        if d[i] > gmax:
            gmax, gwhere = float(d[i]), (b, t_grid[i])
    gate_pass = gmax <= e6.tol_fpr_abs
    rep.gate(f"gate of E6: |bit-true - float| <= {e6.tol_fpr_abs:g} at b in {tuple(e6.gate_by)}",
             f"largest {gmax:.5f} at b {gwhere[0]}, t/t0 {gwhere[1]:g}" if gwhere else "largest 0", gate_pass)

    # R0
    f31 = e31_dir / "counts" / f"b_s{e6.sigma_nu:g}_m{m}_c{c}_ratio.npz"
    r0_ok = None
    if smoke:
        rep.note("R0 not applicable", f"smoke run (n_cal {n_cal}, N {N}; E3.1: {e31.n_cal}, {e31.n_mvm})")
    elif not f31.exists():
        rep.check("R0: E3.1 record present", rel(f31), False)
        r0_ok = False
    else:
        d31 = np.load(f31, allow_pickle=False)
        th31 = float(d31["theta0"])
        c31 = d31["cnt"][:A]
        ok_th = theta0 == th31 and des.get("theta0") == th31
        ok_c = c31.shape == rec["cnt_float_groups"].shape and bool(np.array_equal(c31, rec["cnt_float_groups"]))
        rep.check("R0: theta0 = E3.1", f"{theta0!r}, E3.1 {th31!r} ({rel(f31)})", ok_th)
        rep.check("R0: float band = E3.1 f_band", f"max rel diff {rel_diff(f_float, d31['f_band']):.1e}",
                  close(f_float, d31["f_band"], 1e-14))
        rep.check(f"R0: float counts per array, group and t, arrays 0 ... {A - 1} = E3.1",
                  f"{c31.size} values, {int(np.sum(c31 != rec['cnt_float_groups'])) if ok_c or c31.shape == rec['cnt_float_groups'].shape else 'shape'} differ",
                  ok_c)
        r0_ok = ok_th and ok_c

    # ---------------- log and provenance
    rep.head("")
    rep.head("[run]")
    log_path = ROOT / "logs" / "E6.2" / f"E6.2_{run.name}.log"
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8")
        mm = re.search(r"calibration: theta0 (\S+), full scale (\S+), q \{([^}]*)\}, theta0_code \{([^}]*)\}; "
                       r"PWL band error max (\S+) \(target (\S+)\); coefficients in range (\w+); "
                       r"(\d+) coefficient values differ", text)
        if mm:
            qs = dict((int(k), float(v)) for k, v in re.findall(r"(\d+): ([0-9.eE+-]+)", mm.group(3)))
            tcs = dict((int(k), float(v)) for k, v in re.findall(r"(\d+): ([0-9.eE+-]+)", mm.group(4)))
            ok = (abs(float(mm.group(1)) - theta0) <= 1e-9 * theta0 and abs(float(mm.group(2)) - FS) <= 1e-5 * FS
                  and all(abs(qs.get(b, np.inf) - q[b]) <= 0.6e-5 for b in by_grid)
                  and all(tcs.get(b) == theta0_code[b] for b in by_grid)
                  and abs(float(mm.group(5)) - eps.max()) <= 0.6e-4 and mm.group(7) == str(fits)
                  and rb is not None and int(mm.group(8)) == int(np.sum(rb != base) + np.sum(rd_ != dlt)))
            rep.check("calibration line of the run's log", f"theta0 {mm.group(1)}, FS {mm.group(2)}, "
                      f"band error {mm.group(5)}, {mm.group(8)} differ", ok)
        else:
            rep.check("calibration line of the run's log", rel(log_path), False)
        pat = re.compile(r"b_y (\d+), t/t0 (\S+) \((\w+)\): bit-true (\S+) \[(\S+), (\S+)\], float (\S+), "
                         r"difference (\S+) \[(\S+), (\S+)\](?:, analog law after the ADC (\S+))?")
        n_l, bad = 0, 0
        for line in text.splitlines():
            mm = pat.search(line)
            if not mm:
                continue
            n_l += 1
            key = (int(mm.group(1)), float(mm.group(2)))
            r = fr.get(key)
            if r is None:
                bad += 1
                continue
            got = [float(mm.group(k)) for k in range(4, 11)]
            ref = [float(r[k]) for k in ("fpr_bittrue", "fpr_bittrue_lo", "fpr_bittrue_hi", "fpr_float_ref",
                                         "diff", "diff_lo", "diff_hi")]
            bad += any(abs(x - y) > 0.5e-5 + 1e-12 for x, y in zip(got, ref)) or mm.group(3) != r["mode"]
            if key[0] == e6.by_main:
                bad += mm.group(11) is None or abs(float(mm.group(11)) - float(r["fpr_wrong_rho"])) > 0.5e-5 + 1e-12
        rep.check("per-row lines of the run's log = fpr_bittrue.csv", f"{n_l} lines, {bad} differ",
                  n_l == len(want) and bad == 0)
        mm = re.search(r"gate of E6 .*?: largest ([0-9.eE+-]+): (PASS|FAIL)", text)
        if mm:
            rep.check("gate line of the run's log", f"log largest {mm.group(1)} {mm.group(2)}; here {gmax:.5f} "
                      f"{'PASS' if gate_pass else 'FAIL'}",
                      abs(float(mm.group(1)) - gmax) <= 0.5e-5 + 1e-12 and (mm.group(2) == "PASS") == gate_pass)
        else:
            rep.check("gate line of the run's log", rel(log_path), False)
        r0_lines = re.findall(r"INFO (R0 .*)$", text, re.M)
        line0 = r0_lines[-1] if r0_lines else ""
        if smoke:
            rep.check("R0 line of the run's log (smoke: not applicable)", line0 or "missing",
                      "not applicable" in line0)
        else:
            v = "FAIL" if "FAIL" in line0 else "PASS" if "PASS" in line0 else "missing"
            n_log = re.search(r"band counts differing (\d+)", line0)
            n_here = int(np.sum(c31 != rec["cnt_float_groups"])) if f31.exists() and \
                c31.shape == rec["cnt_float_groups"].shape else None
            ok = bool(line0) and (v == "PASS") == bool(r0_ok) and (n_log is None or int(n_log.group(1)) == n_here)
            rep.check("R0 line of the run's log agrees",
                      f"log {v}" + (f", {n_log.group(1)} counts differing" if n_log else "")
                      + f"; here {'PASS' if r0_ok else 'FAIL'}, {n_here} differing", ok)
    else:
        rep.note("run's log not found", rel(log_path))
    hashes = conf.get("input_sha256", {}) or {}
    n_rec, bad_files = 0, []
    for name, h in hashes.items():
        if name == SELF or h is None:
            continue
        n_rec += 1
        f = ROOT / name
        if not f.exists() or sha256(f) != h:
            bad_files.append(name)
    rep.check("input files recorded in config.json unchanged since the run",
              f"{n_rec} files, {len(bad_files)} differ" + (f" ({', '.join(bad_files)})" if bad_files else ""),
              n_rec > 0 and not bad_files)
    if n_reb < A:
        rep.note("not rebuilt", f"counts of arrays {n_reb} ... {A - 1}: checked through the rates, intervals, "
                                f"bounds and (full run) R0 only")
    return finish(rep, run)


def finish(rep, run):
    verdict = "PASS" if rep.n_bad == 0 and rep.n_ok > 0 else "FAIL"
    rep.head("")
    rep.head(f"{verdict}: {rep.n_ok} checks ok, {rep.n_bad} mismatches")
    if rep.gates_failed:
        rep.head("the gate of E6 fails as recomputed here; the verdict above is the agreement of the run with "
                 "the recomputation")
    try:
        (run / "independent_check.txt").write_text("\n".join(rep.lines) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"report not written: {exc}", file=sys.stderr)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
