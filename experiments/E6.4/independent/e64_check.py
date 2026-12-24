#!/usr/bin/env python3
"""Independent check of an E6.4 run (mixed-width digitized checker through the PWL band evaluator).

Usage, from the project root:

    python3 -B experiments/E6.4/independent/e64_check.py --run results/E6.4/<runstamp> [--log PATH]
        [--e62 results/E6.2/20261220_1350]

The check is written from experiments/E6.4/E6_4_protocol.md and the frozen plans (E6_4_config, E6_2_config,
E6_config, E3_1_config, E3_config, E1_config); the experiment code is not read or imported. It uses
the pieces the protocol keeps unchanged: E3.1's build_array, model.r_moments and model.sigma_digitized,
the readout of encodings and checksum, and the helpers alarm_of, pwl_eval_int, seg_u_of_L and LMAX of
E6_checker_flow. It does

  1. plan and files: config.json against the plan and the protocol constants (a smoke run is
     recognised from config.json and must use 20 calibration arrays, 12 evaluation arrays, 200
     bootstrap replicates and 300 inferences), the input hashes (the run code and this file excepted),
     the outputs present;
  2. the calibration is rebuilt from the calibration arrays: theta0, the full scale, q, theta0_code of
     every variant, the PWL coefficients, the register width and the range check, the band error on
     481 points, the thresholds per t; design.json and band_error.csv are compared;
  3. every evaluation array is rebuilt (all of them unless --arrays N is given): float counts per
     group and t, the counts of every variant, the clipped codes; records/counts.npz is compared
     exactly;
  4. from the stored counts: the bootstrap weights, every row of fpr_bittrue.csv (rates, percentile
     intervals, paired differences, threshold over the float band, clipped share), the gate verdicts,
     and the lines of the run's log (calibration, one per row, gate, R1, R0, R4);
  5. R0 (full run only): theta0, FS, the float counts, the 8-bit PWL counts and coefficients, theta0_code
     at 8 and 10 bits and the 10-bit register counts against the E6.2 run named in E6_4_config.

One line per item goes to stdout and to <run>/independent_check.txt, with the number of values
compared, how many differ and the worst case. The last line is "R3 independent check: PASS" or "FAIL";
the exit code is 0 or 1. The gate of E6 is reported as recomputed; a failing gate does not by itself
fail the check (the check is the agreement of the run with the recomputation).

Readings of the protocol where it leaves a choice (each confirmed by reproducing the smoke records):

  * Outputs: y = s(t) (X @ M(t)), M the direct-readout matrix of encodings.effective_matrix, s(t) the
    inverse of (t/t0)^(-nu) of the array's ratio reference cell, in float64. The float statistic is
    |s r| with r the checksum residual of the direct readout rounded to float32 (E3.1's).
  * FS = 2 max |s y| at t0 over every calibration array, inference and logical column (data and
    checksum); q_b = FS / 2^b, b = 8 and 10 (the bit widths the variants use).
  * Codes: np.round (half to even) of s y / q_b, clipped to [-2^(b-1), 2^(b-1) - 1]. The checksum
    columns use b_ck, the data columns b_d. A code counts as clipped when it lies at either end of
    the range after the clip (a value that rounds exactly to an end included), over every logical
    column and inference; the share is these codes over n_eval N (C + K).
  * RTL residual |(code_ck << log2 m) - c sum_j (code_j << (b_ck - b_d))|, summed over the m data
    columns of the group, in units of q_ck / m.
  * theta0 and theta0_code: np.quantile (linear) at 1 - FPR0 of |s r|, respectively of the RTL residual
    of the variant, at t0, pooled over every calibration array, inference and group.
  * sigma(L): model.r_moments (ratio readout) on np.linspace(0, LMAX, 49) interpolated with np.interp.
    rho_dig(L) = sigma_dig(L) / sigma_dig(0), sigma_dig^2 = sigma^2 + (q_ck^2 + c^2 q_d^2 / m) / 12.
    R1: for equal steps this equals model.sigma_digitized, tested on a grid of (sigma, q).
  * PWL: f_exact(L) = theta0_code rho_dig(L) 2^f, f = 3; nodes np.linspace(0, LMAX, 33); base =
    np.round(f_exact(node_k)), dlt = np.round(f_exact(node_k+1)) - base; the threshold at t is
    pwl_eval_int(base, dlt, seg_u_of_L(ln t, 5, 8)). Register: round(f_exact(ln t)).
  * Register width W_R = b_ck + log2 m + 2 + f; the coefficients fit when base < 2^W_R and
    0 <= dlt < 2^(W_R - 1). Residual width b_ck + log2 m + 1; data shift b_ck - b_d.
  * Threshold over the float band: f_int 2^-f q_ck / m / (theta0 rho(t)), rho from model.r_moments.
  * Band error: |f_hw - f_exact| / f_exact on np.linspace(0, LMAX, 481), written for the PWL variants in
    the order of E6_4_config.VARIANTS.
  * Alarms: float |s r| > theta0 rho(t), strictly; bit-true by alarm_of. Counts per array and t are
    summed over inferences and groups.
  * Bootstrap: one generator SeedSequence([20260821, 62]); replicate b's weights are
    bincount(integers(0, n_eval, n_eval)), drawn replicate after replicate; replicate rate =
    (w . counts) / (sum(w) N K); paired difference from the per-array count differences; intervals
    np.percentile at 2.5 and 97.5 (linear); compared to a relative 1e-12.
  * Gate of E6: largest |pooled bit-true - pooled float| over t, per variant, against 0.005.
  * R0 compares counts and coefficients with the E6.2 record; the clipped counts of the 8-bit PWL and
    the 10-bit register variants are compared with E6.2's 8 and 10 bit counts as well.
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

import pcm_drift  # noqa: E402
from pcm_drift import checksum, encodings, model  # noqa: E402
from pcm_drift.provenance import present_names, same_version  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E6_config import E6Config  # noqa: E402
from E6_2_config import E62Config  # noqa: E402
from E6_4_config import E64Config, VARIANTS  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E3_1_backtest_scale import build_array  # noqa: E402
from E6_checker_flow import LMAX, alarm_of, pwl_eval_int, seg_u_of_L  # noqa: E402

SEED_BASE = 20260821
SELF = "experiments/E6.4/independent/e64_check.py"
RUN_CODE = "experiments/E6.4/E6_4_mixed_width.py"
SMOKE_SIZES = (20, 12, 200, 300)  # calibration arrays, evaluation arrays, bootstrap replicates, inferences
FPR_FIELDS = ["variant", "bits_checksum", "bits_data", "mode", "t_rel", "f_int", "threshold_over_float",
              "fpr_bittrue", "fpr_bittrue_lo", "fpr_bittrue_hi", "fpr_float_ref", "fpr_float_lo",
              "fpr_float_hi", "diff", "diff_lo", "diff_hi", "clipped_code_share"]
BAND_FIELDS = ["variant", "L", "t_rel", "f_exact", "f_hw", "eps_f"]
REQUIRED_INPUTS = ["experiments/E6.4/E6_4_config.py", "experiments/E6.4/E6_4_protocol.md", "experiments/E6.2/E6_2_config.py",
                   "experiments/E6/E6_checker_flow.py", "experiments/E6/E6_config.py",
                   "experiments/E3.1/E3_1_backtest_scale.py", "experiments/E3.1/E3_1_config.py",
                   "experiments/E3/E3_config.py", "experiments/E3/E3_validity_domain_scan.py",
                   "experiments/E1/E1_config.py", "src/pcm_drift/model.py", "src/pcm_drift/encodings.py",
                   "src/pcm_drift/checksum.py"]


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


class Report:
    def __init__(self):
        self.lines = []
        self.n_bad = 0
        self.n_ok = 0
        self.gates = []

    def _emit(self, line):
        self.lines.append(line)
        print(line, flush=True)

    def head(self, text):
        self._emit(text)

    def check(self, name, detail, ok):
        self.n_ok += bool(ok)
        self.n_bad += not ok
        self._emit(f"  {name:<62s} {detail}  {'agree' if ok else 'DIFFER'}")
        return bool(ok)

    def note(self, name, detail):
        self._emit(f"  {name:<62s} {detail}  note")

    def gate(self, name, detail, passed):
        self.gates.append((name, passed))
        self._emit(f"  {name:<62s} {detail}  gate {'PASS' if passed else 'FAIL'}")


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(a, b, rtol=0.0, atol=0.0):
    """(number compared, number differing, worst relative difference) of two arrays."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return max(a.size, b.size, 1), max(a.size, b.size, 1), float("inf")
    if a.size == 0:
        return 0, 0, 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.abs(a - b)
        scale = np.maximum(np.abs(a), np.abs(b))
        bad = ~(np.isfinite(a) & np.isfinite(b) & (d <= atol + rtol * scale))
        rd = np.where(scale > 0, d / np.where(scale > 0, scale, 1.0), d)
    rd = np.where(np.isfinite(a) & np.isfinite(b), rd, np.inf)
    return int(a.size), int(bad.sum()), float(rd.max())


def agree(rep, name, a, b, rtol=0.0, atol=0.0, extra=""):
    n, k, w = compare(a, b, rtol, atol)
    return rep.check(name, f"{n} values, {k} differ, worst {w:.1e}{extra}", k == 0 and n > 0)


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


def code_block(sy, q, b):
    """Clipped integer codes of a block of outputs and the number of codes at either end of the range."""
    lo, hi = -(1 << (b - 1)), (1 << (b - 1)) - 1
    raw = np.round(sy / q)
    cd = np.clip(raw, lo, hi).astype(np.int64)
    return cd, int(np.count_nonzero((cd == lo) | (cd == hi)))


def rtl_residual(ck, dat, bck, bd, K, m, c):
    logm = int(round(np.log2(m)))
    N = ck.shape[0]
    s = dat.reshape(N, K, m).sum(axis=2) << (bck - bd)
    return np.abs((ck << logm) - c * s)


def boot_weights(n_boot, A):
    rng = np.random.default_rng(np.random.SeedSequence([SEED_BASE, 62]))
    W = np.empty((n_boot, A), np.int64)
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, A, A), minlength=A)
    return W


def interval(W, per_array, denom, level):
    Wf = W.astype(np.float64)
    rep = (Wf @ per_array.astype(np.float64)) / (Wf.sum(axis=1)[:, None] * denom)
    return np.percentile(rep, 100 * (1 - level) / 2, axis=0), np.percentile(rep, 100 * (1 + level) / 2, axis=0)


def sigma_dig_mixed(sd, qck, qd, m, c):
    return float(np.sqrt(sd ** 2 + (qck ** 2 + c ** 2 * qd ** 2 / m) / 12.0))


def r1_equal_steps(m, c):
    """Mixed-width rounding variance against model.sigma_digitized at equal steps (c = 1 there)."""
    worst = 0.0
    for sd in (0.01, 0.05, 0.3, 2.0):
        for q in (0.02, 0.1, 0.5):
            a = sigma_dig_mixed(sd, q, q, m, 1)
            b = model.sigma_digitized(sd, q, m)
            worst = max(worst, abs(a - b) / b)
    # the closed form (1 + c^2/m) q^2 / 12
    q = 0.37
    closed = np.sqrt(0.0 + (1.0 + c ** 2 / m) * q * q / 12.0)
    worst = max(worst, abs(sigma_dig_mixed(0.0, q, q, m, c) - closed) / closed)
    return worst


def parse_dict(text, label):
    mm = re.search(re.escape(label) + r" \{([^}]*)\}", text)
    if not mm:
        return None
    return {k: float(v) for k, v in re.findall(r"'(\w+)': ([0-9.eE+-]+)", mm.group(1))} or \
        {int(k): float(v) for k, v in re.findall(r"(\d+): ([0-9.eE+-]+)", mm.group(1))}


def r0_against_e62(rep, e62_dir, own, des, rec, A):
    """R0: the quantities the protocol ties to the E6.2 record. Returns True when all agree."""
    pd, pc = e62_dir / "design.json", e62_dir / "records" / "counts.npz"
    if not (pd.exists() and pc.exists()):
        rep.check("R0: E6.2 record present", f"{rel(pd)}, {rel(pc)}", False)
        return False
    d62 = json.loads(pd.read_text(encoding="utf-8"))
    c62 = np.load(pc, allow_pickle=False)
    oks = []
    oks.append(rep.check("R0: theta0 = E6.2", f"{own['theta0']!r} vs {d62['theta0']!r}",
                         own["theta0"] == d62["theta0"] and des.get("theta0") == d62["theta0"]))
    oks.append(rep.check("R0: FS = E6.2", f"{own['FS']!r} vs {d62['FS']!r}",
                         own["FS"] == d62["FS"] and des.get("FS") == d62["FS"]))
    dv = des.get("variants", {})
    tc62 = d62["theta0_code"]
    oks.append(rep.check("R0: theta0_code at 8 bits (b8_pwl) and 10 bits (b10_register) = E6.2",
                         f"{dv['b8_pwl']['theta0_code']}, {dv['b10_register']['theta0_code']} vs "
                         f"{tc62['8']}, {tc62['10']}",
                         dv["b8_pwl"]["theta0_code"] == tc62["8"] and dv["b10_register"]["theta0_code"] == tc62["10"]
                         and own["theta0_code"]["b8_pwl"] == tc62["8"]
                         and own["theta0_code"]["b10_register"] == tc62["10"]))
    oks.append(rep.check("R0: 8-bit PWL coefficients = E6.2",
                         f"{len(d62['base'])} base and {len(d62['dlt'])} dlt",
                         dv["b8_pwl"].get("base") == d62["base"] and dv["b8_pwl"].get("dlt") == d62["dlt"]))
    pairs = [("cnt_float_groups", "cnt_float_groups"), ("cnt_float", "cnt_float"),
             ("cnt_bittrue_b8_pwl", "cnt_bittrue_8"), ("cnt_bittrue_b10_register", "cnt_bittrue_10"),
             ("clipped_b8_pwl", "clipped_8"), ("clipped_b10_register", "clipped_10")]
    for mine, theirs in pairs:
        a, b = rec[mine][:A], c62[theirs][:A]
        n, k, w = compare(a, b)
        oks.append(rep.check(f"R0: {mine} = E6.2 {theirs}", f"{n} values, {k} differ, worst {w:.1e}",
                             k == 0 and n > 0))
    return all(oks)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="results/E6.4/<runstamp>")
    ap.add_argument("--log", default=None, help="log of the run (default logs/E6.4/E6.4_<runstamp>.log)")
    ap.add_argument("--arrays", default="all", help="evaluation arrays rebuilt: 'all' or N")
    ap.add_argument("--e62", default=None, help="E6.2 record for R0 (default: the run named in E6_4_config)")
    args = ap.parse_args()
    run = Path(args.run)
    run = (run if run.is_absolute() else Path.cwd() / run).resolve()

    cfg, e3, e31, e6, e62, e64 = E1Config(), E3Config(), E31Config(), E6Config(), E62Config(), E64Config()
    p = physics_params(cfg)
    rep = Report()
    rep.head(f"R3 independent check of E6.4 run {run.name} ({rel(run)})")
    rep.head("written from experiments/E6.4/E6_4_protocol.md and the frozen plan; the experiment code is not used")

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
    rep.check("E6_config: FPR0 0.01, gate 0.005", f"{e6.fpr0:g}, {e6.tol_fpr_abs:g}",
              e6.fpr0 == 0.01 and e6.tol_fpr_abs == 0.005)
    rep.check("E3_config: t/t0 = 10^0 ... 10^8, seed base",
              f"{len(e3.t_rel_grid)} points, {e3.seed_base}",
              list(e3.t_rel_grid) == [10.0 ** k for k in range(9)] and e3.seed_base == SEED_BASE)
    rep.check("E3_1_config: N, branches (cal 15/16, eval 25/26)",
              f"{e31.n_mvm}, {e31.branch_cal_device}/{e31.branch_cal_inputs}, "
              f"{e31.branch_eval_device}/{e31.branch_eval_inputs}",
              e31.n_mvm == 2000 and (e31.branch_cal_device, e31.branch_cal_inputs, e31.branch_eval_device,
                                     e31.branch_eval_inputs) == (15, 16, 25, 26))
    rep.check("E1_config: R = C = 128", f"{cfg.R}, {cfg.C}", cfg.R == 128 and cfg.C == 128)
    want_variants = [("b8_pwl", 8, 8, "pwl"), ("b10_register", 10, 10, "register"), ("b10_pwl", 10, 10, "pwl"),
                     ("ck10_d8_pwl", 10, 8, "pwl"), ("ck10_d8_register", 10, 8, "register")]
    rep.check("E6_4_config: VARIANTS", f"{[v[0] for v in VARIANTS]}", [tuple(v) for v in VARIANTS] == want_variants)
    rep.check("E6_4_config: R0 reference run", e64.r0_e62_run, e64.r0_e62_run == "20261220_1350")

    conf_path = run / "config.json"
    if not conf_path.exists():
        rep.check("config.json present", rel(conf_path), False)
        return finish(rep, run)
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    smoke = bool(conf.get("cli_args", {}).get("smoke", False))
    as_json = lambda o: json.loads(json.dumps(dataclasses.asdict(o)))  # noqa: E731
    rep.check("config.json: config = E6_4_config, e6 = E6_config, e62 = E6_2_config", "all fields",
              conf.get("config") == as_json(e64) and conf.get("e6") == as_json(e6) and conf.get("e62") == as_json(e62))
    rep.check("config.json: variants = E6_4_config.VARIANTS", f"{len(conf.get('variants', []))} variants",
              [tuple(v) for v in conf.get("variants", [])] == want_variants)
    rep.check("config.json: runstamp = run directory; smoke flag agrees with the name",
              f"{conf.get('runstamp')}, smoke {smoke}",
              conf.get("runstamp") == run.name and smoke == run.name.endswith("_smoke"))
    rep.check("config.json: pcm_drift version", f"{conf.get('pcm_drift_version')}",
              conf.get("pcm_drift_version") == pcm_drift.__version__)
    n_cal, A, N, n_boot_cfg = (int(conf.get(k, -1)) for k in ("n_cal", "n_eval", "n_mvm", "n_boot"))
    if smoke:
        rep.check("config.json: smoke sizes (calibration, evaluation, inferences, replicates)",
                  f"{n_cal}, {A}, {N}, {n_boot_cfg}", (n_cal, A, n_boot_cfg, N) == (
                      SMOKE_SIZES[0], SMOKE_SIZES[1], SMOKE_SIZES[2], SMOKE_SIZES[3]))
    else:
        rep.check("config.json: full sizes (calibration, evaluation, inferences, replicates)",
                  f"{n_cal}, {A}, {N}, {n_boot_cfg}",
                  (n_cal, A, N, n_boot_cfg) == (e62.n_cal, e62.n_eval, e31.n_mvm, e62.n_boot))
    if min(n_cal, A, N, n_boot_cfg) <= 0:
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
    t_grid = list(e3.t_rel_grid)
    T = len(t_grid)
    m, c, fb = e6.m, e6.c, e6.f_frac_bits
    C = cfg.C
    K = C // m
    names = [v[0] for v in want_variants]
    rep.check("fpr_bittrue.csv columns", f"{len(fpr_fields or [])} columns", fpr_fields == FPR_FIELDS)
    rep.check("band_error.csv columns", f"{len(be_fields or [])} columns", be_fields == BAND_FIELDS)
    fr = {}
    for r in fpr_rows:
        try:
            fr[(r["variant"], float(r["t_rel"]))] = r
        except (KeyError, ValueError, TypeError):
            pass
    want = {(n, t) for n in names for t in t_grid}
    rep.check("fpr_bittrue.csv: one row per (variant, t)", f"{len(fpr_rows)} rows, {len(want)} expected",
              len(fpr_rows) == len(want) and set(fr) == want)
    need = {"t_rel", "cnt_float", "cnt_float_groups", "weights"} | {f"cnt_bittrue_{n}" for n in names} | \
        {f"clipped_{n}" for n in names}
    rep.check("records/counts.npz: arrays present", f"{len(rec.files)} arrays, missing {sorted(need - set(rec.files))}",
              need <= set(rec.files))
    if set(fr) != want or not need <= set(rec.files) or fpr_fields != FPR_FIELDS:
        return finish(rep, run)
    shapes = all(rec[k].shape == (A, T) for k in ["cnt_float"] + [f"cnt_bittrue_{n}" for n in names]
                 + [f"clipped_{n}" for n in names]) and rec["cnt_float_groups"].shape == (A, T, K) \
        and rec["weights"].shape == (n_boot_cfg, A)
    rep.check("records: counts (arrays, t), groups (arrays, t, K), weights (replicates, arrays)",
              f"{rec['cnt_float'].shape}, {rec['cnt_float_groups'].shape}, {rec['weights'].shape}",
              shapes and list(rec["t_rel"]) == t_grid)
    if not shapes:
        return finish(rep, run)
    n_boot = n_boot_cfg

    # ---------------- calibration
    rep.head("")
    rep.head(f"[calibration] {n_cal} calibration arrays, N {N}")
    bit_set = sorted({v[1] for v in want_variants} | {v[2] for v in want_variants})
    stat0 = []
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
    q = {b: FS / (2 ** b) for b in bit_set}
    resid0 = {n: [] for n in names}
    for a in range(n_cal):
        state, layout, X = build_array("b", e6.sigma_nu, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs,
                                       cfg, e3, N)
        sy, _ = outputs(state, layout, X, 1.0, cfg)
        cdb = {b: (code_block(sy[:, :C], q[b], b)[0], code_block(sy[:, C:], q[b], b)[0]) for b in bit_set}
        for n, bck, bd, _mode in want_variants:
            resid0[n].append(rtl_residual(cdb[bck][1], cdb[bd][0], bck, bd, K, m, c).ravel().astype(np.int32))
    theta0_code = {}
    for n in names:
        theta0_code[n] = float(np.quantile(np.concatenate(resid0[n]), 1.0 - e6.fpr0))
    del resid0
    agree(rep, "theta0: 99 % of |s r| at t0 (calibration arrays)", [theta0], [des.get("theta0")],
          extra=f"; {theta0!r}")
    agree(rep, "FS = 2 max |s y| at t0", [FS], [des.get("FS")], extra=f"; {FS!r}")
    dq = des.get("q", {}) or {}
    agree(rep, "q_b = FS / 2^b (b = 8, 10)", [q[8], q[10]], [dq.get("8", np.nan), dq.get("10", np.nan)])
    dv = des.get("variants", {}) or {}
    rep.check("design.json: variants", f"{list(dv)}", list(dv) == names)
    own_var = {}
    # sigma(L) interpolant, 49 points
    Lgrid = np.linspace(0.0, LMAX, 49)
    sd_grid = np.array([model.r_moments("b", m, float(L), e6.sigma_nu, p, True, lam_scale=c)[1] for L in Lgrid])
    sd0_an = float(np.interp(0.0, Lgrid, sd_grid))

    def sd_an(L):
        return float(np.interp(L, Lgrid, sd_grid))

    nsl, ub = e6.n_seg_log, e6.u_bits
    nseg = 1 << nsl
    logm = int(round(np.log2(m)))
    nodes = np.linspace(0.0, LMAX, nseg + 1)
    Ld = np.linspace(0.0, LMAX, 481)
    segd, ud = seg_u_of_L(Ld, nsl, ub)
    _, sd0 = model.r_moments("b", m, 0.0, e6.sigma_nu, p, True, lam_scale=c)
    f_float = np.empty(T)
    rho_f = np.empty(T)
    for ti, t in enumerate(t_grid):
        rho_f[ti] = model.r_moments("b", m, float(np.log(t)), e6.sigma_nu, p, True, lam_scale=c)[1] / sd0
        f_float[ti] = theta0 * rho_f[ti]
    be_blocks = []
    for n, bck, bd, mode in want_variants:
        tcode = theta0_code[n]

        def rho_dig(L, bck=bck, bd=bd):
            return sigma_dig_mixed(sd_an(L), q[bck], q[bd], m, c) / sigma_dig_mixed(sd0_an, q[bck], q[bd], m, c)

        def f_exact(L, tcode=tcode, rho_dig=rho_dig):
            return tcode * rho_dig(L) * (1 << fb)

        WR = bck + logm + 2 + fb
        info = {"WR": WR, "data_shift": bck - bd, "residual_bits": bck + logm + 1}
        if mode == "pwl":
            base = np.round([f_exact(L) for L in nodes[:-1]]).astype(np.int64)
            ends = np.round([f_exact(L) for L in nodes[1:]]).astype(np.int64)
            dlt = ends - base
            info["base"], info["dlt"] = base, dlt
            info["fits"] = bool(base.max() < 2 ** WR and dlt.max() < 2 ** (WR - 1) and dlt.min() >= 0)
            f_hw = pwl_eval_int(base, dlt, segd, ud, ub).astype(float)
            f_ex = np.array([f_exact(L) for L in Ld])
            eps = np.abs(f_hw - f_ex) / f_ex
            info["eps_max"] = float(eps.max())
            be_blocks.append((n, f_ex, f_hw, eps))
            fi = []
            for t in t_grid:
                seg, u = seg_u_of_L(np.array([float(np.log(t))]), nsl, ub)
                fi.append(int(pwl_eval_int(base, dlt, seg, u, ub)[0]))
            info["f_int"] = np.array(fi, np.int64)
        else:
            info["f_int"] = np.array([int(round(f_exact(float(np.log(t))))) for t in t_grid], np.int64)
        info["thr_ratio"] = info["f_int"] * 2.0 ** (-fb) * q[bck] / m / f_float
        own_var[n] = info
        d = dv.get(n, {})
        rep.check(f"design.json {n}: bits, mode, theta0_code, W_R, shift, residual width",
                  f"theta0_code {tcode}, W_R {WR}, shift {bck - bd}, residual {info['residual_bits']} bits",
                  (d.get("bits_checksum"), d.get("bits_data"), d.get("mode"), d.get("theta0_code"), d.get("WR"),
                   d.get("data_shift"), d.get("residual_bits"))
                  == (bck, bd, mode, tcode, WR, bck - bd, info["residual_bits"]))
        agree(rep, f"design.json {n}: threshold at t0 over the float band", [info["thr_ratio"][0]],
              [d.get("threshold_t0_over_float", np.nan)], rtol=1e-12, extra=f"; {info['thr_ratio'][0]:.4f}")
        if mode == "pwl":
            rep.check(f"design.json {n}: PWL coefficients (32 base, 32 dlt) and range check",
                      f"base {int(base[0])} ... {int(base[-1])}, dlt {int(dlt.min())} ... {int(dlt.max())}, "
                      f"fit {info['fits']}",
                      d.get("base") == base.tolist() and d.get("dlt") == dlt.tolist()
                      and d.get("coefficients_in_range") is info["fits"])
            agree(rep, f"design.json {n}: largest PWL error", [info["eps_max"]], [d.get("eps_max", np.nan)],
                  rtol=1e-12, extra=f"; {info['eps_max']:.5f}")
        else:
            rep.check(f"design.json {n}: no PWL fields (register mode)", "",
                      not any(k in d for k in ("base", "dlt", "eps_max")))
    rep.check("design.json: n_seg, u_bits, f_frac_bits", f"{nseg}, {ub}, {fb}",
              (des.get("n_seg"), des.get("u_bits"), des.get("f_frac_bits")) == (nseg, ub, fb))
    # band_error.csv
    exp_rows = sum(1 for v in want_variants if v[3] == "pwl") * len(Ld)
    ok_names = [r["variant"] for r in be_rows] == [n for n, *_ in be_blocks for _ in Ld]
    if len(be_rows) == exp_rows and ok_names:
        got = np.array([[float(r[k]) for k in BAND_FIELDS[1:]] for r in be_rows])
        exp = np.concatenate([np.column_stack([Ld, np.exp(Ld), fx, fh, ep]) for _, fx, fh, ep in be_blocks])
        agree(rep, "band_error.csv: L, t_rel, f_exact, f_hw, eps_f (481 points per PWL variant)",
              got, exp, rtol=1e-11, atol=1e-15, extra=f"; {len(be_rows)} rows")
    else:
        rep.check("band_error.csv: rows and variant order", f"{len(be_rows)} rows, {exp_rows} expected", False)
    # fpr_bittrue.csv threshold columns
    for n, bck, bd, mode in want_variants:
        rows = [fr[(n, t)] for t in t_grid]
        rep.check(f"fpr_bittrue.csv {n}: bits, mode, f_int per t",
                  f"{int(own_var[n]['f_int'][0])} ... {int(own_var[n]['f_int'][-1])}",
                  all((int(r["bits_checksum"]), int(r["bits_data"]), r["mode"]) == (bck, bd, mode) for r in rows)
                  and [int(float(r["f_int"])) for r in rows] == own_var[n]["f_int"].tolist())
        agree(rep, f"fpr_bittrue.csv {n}: threshold over the float band",
              [float(r["threshold_over_float"]) for r in rows], own_var[n]["thr_ratio"], rtol=1e-12)
    r1_worst = r1_equal_steps(m, c)
    r1_ok = r1_worst <= 1e-14

    # ---------------- evaluation arrays
    n_reb = A if str(args.arrays).lower() == "all" else min(int(args.arrays), A)
    rep.head("")
    rep.head(f"[evaluation] {A} evaluation arrays, {n_reb} rebuilt, {T} times, K {K}")
    own = {"cnt_float_groups": np.zeros((n_reb, T, K), np.int64)}
    for n in names:
        own[f"cnt_bittrue_{n}"] = np.zeros((n_reb, T), np.int64)
        own[f"clipped_{n}"] = np.zeros((n_reb, T), np.int64)
    for a in range(n_reb):
        state, layout, X = build_array("b", e6.sigma_nu, m, c, a, e31.branch_eval_device, e31.branch_eval_inputs,
                                       cfg, e3, N)
        for ti, t in enumerate(t_grid):
            sy, st = outputs(state, layout, X, t, cfg)
            own["cnt_float_groups"][a, ti] = (st > f_float[ti]).sum(axis=0)
            cd, ncl = {}, {}
            for b in bit_set:
                dc, nd = code_block(sy[:, :C], q[b], b)
                kc, nk_ = code_block(sy[:, C:], q[b], b)
                cd[b], ncl[b] = (dc, kc), (nd, nk_)
            for n, bck, bd, _mode in want_variants:
                rr = rtl_residual(cd[bck][1], cd[bd][0], bck, bd, K, m, c)
                own[f"cnt_bittrue_{n}"][a, ti] = int(alarm_of(rr, int(own_var[n]["f_int"][ti]), fb).sum())
                own[f"clipped_{n}"][a, ti] = ncl[bd][0] + ncl[bck][1]
    for key in ["cnt_float_groups"] + [f"cnt_bittrue_{n}" for n in names] + [f"clipped_{n}" for n in names]:
        n_, k_, w_ = compare(rec[key][:n_reb], own[key])
        rep.check(f"{key}: arrays 0 ... {n_reb - 1} (rebuilt)",
                  f"{n_} values, {k_} differ, worst {w_:.1e}; sum here {int(own[key].sum())}, "
                  f"stored {int(rec[key][:n_reb].sum())}", k_ == 0 and n_ > 0)
    agree(rep, "cnt_float = stored group counts summed (all arrays)", rec["cnt_float"],
          rec["cnt_float_groups"].sum(axis=2))
    lim = {"cnt_float": N * K, **{f"cnt_bittrue_{n}": N * K for n in names},
           **{f"clipped_{n}": N * (C + K) for n in names}}
    rep.check("stored counts within [0, N K] (clipped within [0, N (C + K)])", "all arrays",
              all(bool(np.all((rec[k] >= 0) & (rec[k] <= v))) for k, v in lim.items()))

    # ---------------- rates and intervals
    rep.head("")
    rep.head(f"[rates] {n_boot} bootstrap replicates")
    W = boot_weights(n_boot, A)
    n_, k_, w_ = compare(W, rec["weights"].astype(np.int64))
    rep.check("bootstrap weights regenerated = stored", f"{n_} values, {k_} differ", k_ == 0)
    nk = float(N * K)
    cf = rec["cnt_float"]
    fpr_float = cf.sum(axis=0) / (A * nk)
    lo_f, hi_f = interval(W, cf, nk, e62.ci_level)
    gate = {}
    for n, bck, bd, mode in want_variants:
        rows = [fr[(n, t)] for t in t_grid]
        col = lambda k: np.array([float(r[k]) for r in rows])   # noqa: E731
        cb = rec[f"cnt_bittrue_{n}"]
        fpr_b = cb.sum(axis=0) / (A * nk)
        lo_b, hi_b = interval(W, cb, nk, e62.ci_level)
        diff = fpr_b - fpr_float
        lo_d, hi_d = interval(W, cb - cf, nk, e62.ci_level)
        clip_share = rec[f"clipped_{n}"].sum(axis=0) / (A * N * (C + K))
        agree(rep, f"{n}: bit-true rate and interval", np.concatenate([col("fpr_bittrue"), col("fpr_bittrue_lo"),
              col("fpr_bittrue_hi")]), np.concatenate([fpr_b, lo_b, hi_b]), rtol=1e-12, atol=1e-16,
              extra=f"; rates {fpr_b.min():.5f} ... {fpr_b.max():.5f}")
        agree(rep, f"{n}: float rate and interval", np.concatenate([col("fpr_float_ref"), col("fpr_float_lo"),
              col("fpr_float_hi")]), np.concatenate([fpr_float, lo_f, hi_f]), rtol=1e-12, atol=1e-16)
        agree(rep, f"{n}: paired difference and interval", np.concatenate([col("diff"), col("diff_lo"),
              col("diff_hi")]), np.concatenate([diff, lo_d, hi_d]), rtol=1e-12, atol=1e-15,
              extra=f"; {diff.min():+.5f} ... {diff.max():+.5f}")
        agree(rep, f"{n}: clipped code share", col("clipped_code_share"), clip_share, rtol=1e-12, atol=1e-18,
              extra=f"; at most {clip_share.max():.3e}")
        gate[n] = (float(np.abs(diff).max()), t_grid[int(np.argmax(np.abs(diff)))])
    gate_pass = {n: gate[n][0] <= e6.tol_fpr_abs for n in names}
    for n in names:
        rep.gate(f"gate of E6, {n}: |bit-true - float| <= {e6.tol_fpr_abs:g} at every t",
                 f"largest {gate[n][0]:.5f} at t/t0 {gate[n][1]:g}", gate_pass[n])

    # ---------------- R0
    r0_ok = None
    own_hdr = {"theta0": theta0, "FS": FS, "theta0_code": theta0_code}
    rep.head("")
    rep.head("[R0]")
    if smoke:
        rep.note("R0 not applicable", f"smoke run (n_cal {n_cal}, n_eval {A}, N {N})")
    else:
        e62_dir = Path(args.e62) if args.e62 else Path("results/E6.2") / e64.r0_e62_run
        e62_dir = (e62_dir if e62_dir.is_absolute() else ROOT / e62_dir).resolve()
        r0_ok = r0_against_e62(rep, e62_dir, own_hdr, des, rec, A)

    # ---------------- log and provenance
    rep.head("")
    rep.head("[run]")
    log_path = Path(args.log) if args.log else ROOT / "logs" / "E6.4" / f"E6.4_{run.name}.log"
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8")
        mm = re.search(r"calibration: theta0 (\S+), full scale (\S+), q \{([^}]*)\}; theta0_code \{([^}]*)\}; "
                       r"threshold at t0 over the float band \{([^}]*)\}; PWL band error max \{([^}]*)\}; "
                       r"coefficients in range (\w+)", text)
        if mm:
            kv = lambda s: {k: float(v) for k, v in re.findall(r"'?(\w+)'?: ([0-9.eE+-]+)", s)}   # noqa: E731
            qs, tcs, thr, eps_l = kv(mm.group(3)), kv(mm.group(4)), kv(mm.group(5)), kv(mm.group(6))
            pwl_names = [v[0] for v in want_variants if v[3] == "pwl"]
            fits_all = all(own_var[n]["fits"] for n in pwl_names)
            ok = (abs(float(mm.group(1)) - theta0) <= 1e-9 * theta0 and abs(float(mm.group(2)) - FS) <= 0.6e-4
                  and set(qs) == {"8", "10"} and all(abs(qs[str(b)] - q[b]) <= 0.6e-6 for b in (8, 10))
                  and set(tcs) == set(names) and all(tcs[n] == theta0_code[n] for n in names)
                  and set(thr) == set(names)
                  and all(abs(thr[n] - own_var[n]["thr_ratio"][0]) <= 0.6e-4 for n in names)
                  and set(eps_l) == set(pwl_names)
                  and all(abs(eps_l[n] - own_var[n]["eps_max"]) <= 0.6e-4 for n in pwl_names)
                  and mm.group(7) == str(fits_all))
            rep.check("calibration line of the run's log", f"theta0 {mm.group(1)}, FS {mm.group(2)}, "
                      f"in range {mm.group(7)}", ok)
        else:
            rep.check("calibration line of the run's log", rel(log_path), False)
        pat = re.compile(r"(\w+), t/t0 ([0-9.eE+-]+): bit-true (\S+) \[(\S+), (\S+)\], float (\S+), "
                         r"difference (\S+) \[(\S+), (\S+)\], threshold over the float band (\S+)")
        seen, bad = set(), 0
        for line in text.splitlines():
            mm = pat.search(line)
            if not mm:
                continue
            key = (mm.group(1), float(mm.group(2)))
            r = fr.get(key)
            if r is None or key in seen:
                bad += 1
                continue
            seen.add(key)
            got = [float(mm.group(k)) for k in range(3, 10)]
            ref = [float(r[k]) for k in ("fpr_bittrue", "fpr_bittrue_lo", "fpr_bittrue_hi", "fpr_float_ref",
                                         "diff", "diff_lo", "diff_hi")]
            bad += any(abs(x - y) > 0.5e-5 + 1e-12 for x, y in zip(got, ref))
            bad += abs(float(mm.group(10)) - float(r["threshold_over_float"])) > 0.5e-4 + 1e-12
        rep.check("per-row lines of the run's log = fpr_bittrue.csv", f"{len(seen)} lines, {bad} differ",
                  len(seen) == len(want) and bad == 0)
        glines = re.findall(r"gate of E6 .*?, (\w+): largest ([0-9.eE+-]+): (PASS|FAIL)", text)
        gbad = [n for n, v, s in glines if n not in gate or abs(float(v) - gate[n][0]) > 0.5e-5 + 1e-12
                or (s == "PASS") != gate_pass[n]]
        rep.check("gate lines of the run's log", f"{len(glines)} lines, {len(gbad)} differ",
                  len(glines) == len(names) and {n for n, _, _ in glines} == set(names) and not gbad)
        l1 = re.findall(r"INFO (R1 .*)$", text, re.M)
        v1 = ("PASS" if l1 and l1[-1].rstrip().endswith("PASS") else "FAIL" if l1 else "missing")
        rep.check("R1 line of the run's log; mixed-width variance at equal steps",
                  f"log {v1}; here worst relative difference {r1_worst:.1e}", v1 == "PASS" and r1_ok)
        l0 = re.findall(r"INFO (R0 .*)$", text, re.M)
        line0 = l0[-1] if l0 else ""
        if smoke:
            rep.check("R0 line of the run's log (smoke: not applicable)", line0 or "missing",
                      "not applicable" in line0)
        else:
            v0 = "FAIL" if "FAIL" in line0 else "PASS" if "PASS" in line0 else "missing"
            rep.check("R0 line of the run's log agrees", f"log {v0}; here {'PASS' if r0_ok else 'FAIL'}",
                      bool(line0) and (v0 == "PASS") == bool(r0_ok))
        l4 = re.findall(r"INFO (R4 .*)$", text, re.M)
        fits_all = all(own_var[n]["fits"] for n in names if "fits" in own_var[n])
        v4 = ("PASS" if l4 and l4[-1].rstrip().endswith("PASS") else "FAIL" if l4 else "missing")
        rep.check("R4 line of the run's log; coefficients fit W_R", f"log {v4}; here fit {fits_all}",
                  v4 == "PASS" and fits_all)
        first = text.splitlines()[0] if text.splitlines() else ""
        mm = re.search(r"E6\.4 run (\S+) starting \(smoke=(\w+), (\d+) calibration and (\d+) evaluation arrays, "
                       r"(\d+) inferences, (\d+) variants\)", first)
        rep.check("first line of the run's log: stamp, smoke flag, sizes",
                  mm.group(0) if mm else first[:60],
                  bool(mm) and mm.group(1) == run.name and (mm.group(2) == "True") == smoke
                  and (int(mm.group(3)), int(mm.group(4)), int(mm.group(5)), int(mm.group(6)))
                  == (n_cal, A, N, len(names)))
        mm = ([None] + list(re.finditer(r"INFO (\d+) of (\d+) evaluation arrays", text)))[-1]        # the last progress line
        rep.check("progress line of the run's log: evaluation arrays", mm.group(0) if mm else "missing",
                  bool(mm) and int(mm.group(1)) == A and int(mm.group(2)) == A)
        rep.check("last line of the run's log names this run", "traces to " + f"results/E6.4/{run.name}",
                  f"traces to results/E6.4/{run.name}" in text.strip().splitlines()[-1] and "complete in" in text.strip().splitlines()[-1])
    else:
        rep.check("run's log found", rel(log_path), False)
    hashes = present_names(conf.get("input_sha256", {}) or {})
    missing = [f for f in REQUIRED_INPUTS if f not in hashes]
    n_rec, bad_files = 0, []
    for name, h in hashes.items():
        if name in (SELF, RUN_CODE):
            continue
        n_rec += 1
        if not same_version(ROOT, name, h):
            bad_files.append(name)
    rep.check("input files recorded in config.json: the files or a version of them in the history (run code and this file excepted)",
              f"{n_rec} files, {len(bad_files)} differ" + (f" ({', '.join(bad_files)})" if bad_files else "")
              + (f"; not recorded: {', '.join(missing)}" if missing else ""),
              n_rec > 0 and not bad_files and not missing)
    if n_reb < A:
        rep.note("not rebuilt", f"counts of arrays {n_reb} ... {A - 1}: checked through the rates, intervals "
                                f"and bounds only")
    return finish(rep, run)


def finish(rep, run):
    ok = rep.n_bad == 0 and rep.n_ok > 0
    rep.head("")
    rep.head(f"{rep.n_ok} items agree, {rep.n_bad} differ")
    for name, passed in rep.gates:
        if not passed:
            rep.head("the gate of E6 fails as recomputed here (" + name.split(",")[1].split(":")[0].strip() +
                     "); it is reported, and the verdict below is the agreement of the run with the recomputation")
    rep.head(f"R3 independent check: {'PASS' if ok else 'FAIL'}")
    try:
        (run / "independent_check.txt").write_text("\n".join(rep.lines) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"report not written: {exc}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
