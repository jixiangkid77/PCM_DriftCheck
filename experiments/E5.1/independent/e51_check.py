#!/usr/bin/env python3
"""Independent check of Part A of an E5.1 run (E5's fault-class table at ensemble scale).

Usage, from the project root:

    python3 -B experiments/E5.1/independent/e51_check.py --run results/E5.1/<runstamp>
        [--arrays all | --arrays N] [--e31 results/E3.1/20261220_0404]

The check is written from experiments/E5.1/E5_1_protocol.md (Part A) and the
frozen plan alone; the experiment code (E5_1_fault_classes.py and the E9.1
engine it uses for Part B) is not read or imported. Part B has its own
check (experiments/E9.1/independent/e91_check.py). For each encoding
(a, b) it

  1. checks the plan: E5_1_config, E3_config, E3_1_config and E1_config
     against the protocol, and the sizes the run used against config.json;
  2. rebuilds theta0 from the E3.1 calibration ensemble (branches 15/16:
     the 99 % quantile of |s r| at t0, r rounded to float32 as E3.1 forms
     it, pooled over the calibration arrays) and the band theta0 rho(t),
     rho = sigma_r(t) / sigma_r(t0) of model.r_moments (ratio readout), with
     mu_hat(t) of model.r_moments for encoding a and 0 for b;
  3. regenerates every trial from SeedSequence([20260821, 19, encoding id,
     sigma index, m index, c index]) in E5's order (class, then t; array,
     row, column, inference, branch, sign) and checks the per-array trial
     counts of the records for every array;
  4. rebuilds the evaluation arrays (branches 25/26; all of them by default,
     the first N with --arrays N) and recomputes, for every class and t, the
     hits of all trials that fall in them, with the class arithmetic written
     out here (and compared with E5's class_dm on the same trials), against
     the per-array hits of records/table.npz, exactly;
  5. recomputes the fault-free band counts of the rebuilt arrays (and the
     residuals against E3.1's array_stats), the fault-free rate column from
     the stored counts, and R0: theta0, the band and the band counts of the
     first n_eval arrays against E3.1's record;
  6. checks p1 = hits / trials, recomputes the 95 % percentile interval from
     2000 regenerated array-bootstrap weight vectors applied to the stored
     per-array hits and trials, the model p1 of model.predict_p1 and
     N90 = ln 0.1 / ln(1 - p1);
  7. compares the Part A lines of the run's log at t0 with the table, and
     the input hashes recorded in config.json with the current files.

Coverage: the default rebuilds every evaluation array, so every trial's
hit is recomputed (about a minute for a full run on one core). With
--arrays N only the first N arrays are rebuilt; the hits of the others then
enter through exact relations only (their sum with the rebuilt ones equals
hits = p1 x trials of the table, each lies in [0, trials_a] with trials_a
regenerated exactly, and they determine the bootstrap intervals, which are
recomputed from them), so a compensating change of hits between two arrays
outside the sample that also left the intervals unchanged would not be seen.

One line per check (ok / MISMATCH, with numbers) goes to stdout and to
<run>/independent_check.txt; paths are written relative to the project root.
Exit code 0 on PASS, 1 otherwise.

Readings of the protocol where it leaves a choice:

  * Indices of the fault seed: sigma, m and c indices are positions in
    E3Config's grids (0.02 -> 2, 16 -> 1, 1 -> 0), as in E5; encoding id
    a = 0, b = 1.
  * Draws per (class, t): array integers(0, n_eval), row integers(0, R),
    data column integers(0, C), inference integers(0, N), branch
    integers(0, 2), sign +1 if integers(0, 2) == 0 else -1, each of
    n_trials values, one generator per encoding over all classes and t.
  * The residual r of a trial is the float32-rounded checksum residual of
    the healthy array at that t (direct readout, then the ratio scale
    s(t) = 1 / (t/t0)^(-nu_ref) of the array's ratio reference cell);
    r' = r - lam x_i dM with dM the
    OFF-domain matrix-entry deviation of E5's class_dm and lam = c / m; a hit
    when |s r' - mu_hat(t)| > band(t), strictly.
  * Class arithmetic (E5): sa0 / sa1 set the faulted physical cell to
    g_min / g_max without drift; soft_abs moves its g0 by +-delta (floored
    at g0_floor) keeping its nu; sign_flip swaps the pair of encoding b and
    reprograms encoding a's cell to the opposite value with the same
    relative programming error and nu (floored); encoding b's branch picks
    the positive (0) or negative (1) cell, whose deviation enters with sign
    +1 / -1.
  * theta0: np.quantile(..., 1 - FPR0) with numpy's default (linear)
    method, FPR0 = 0.01, pooled over every calibration array, inference and
    group; band = theta0 x (sigma_r(t) / sigma_r(t0)) as E3.1 forms it.
  * Fault-free rate: the band counts of records/table.npz summed over arrays
    and groups, divided by n_eval N K.
  * Bootstrap: one generator per encoding, SeedSequence([20260821, 29,
    encoding id]); replicate b's weights are the counts
    bincount(integers(0, n_eval, n_eval)), drawn replicate after replicate
    and shared by every class and t of the encoding; replicate
    p1 = (w . hits) / (w . trials); interval = np.percentile of the
    replicates at 2.5 and 97.5 (linear). Compared to a relative 1e-12.
  * p1_model: model.predict_p1 with the deviation nodes of
    model.fault_dm_nodes, the ratio readout, the band, lam_scale = c and the
    centering mu_hat for encoding a (0 for b); N90 = ln 0.1 / ln(1 - p1)
    for 0 < p1 < 1, inf otherwise. Both compared to a relative 1e-12.
  * Sizes: a full run must use the protocol's (500 evaluation arrays, 500
    calibration arrays, N = 2000, 20,000 trials, 2000 replicates). In a
    smoke run the reduced sizes are taken from config.json (plan.e51.n_eval,
    plan.n_cal, plan.e9.n_mvm, plan.e51.n_boot) and the trial count from
    table.csv, which must equal plan.e51.n_trials; R0 is not applicable
    there (its calibration and inputs differ from E3.1's) and is listed as a
    note.
  * Comparisons: counts and theta0 exactly; the band, mu_hat and the
    fault-free rate to a relative 1e-14.
  * Log: the 'part A, t0, encoding ...' lines of logs/E5.1/E5.1_<runstamp>.log
    (p1, interval and model printed to four decimals, N90 to four
    significant digits) must agree with table.csv to that precision, one
    line per encoding and class.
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
from pcm_drift.provenance import present_names, same_version  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E5_1_config import E51Config  # noqa: E402
from E3_validity_domain_scan import ENC_ID, physics_params  # noqa: E402
from E3_1_backtest_scale import array_stats, build_array  # noqa: E402
from E5_fault_class_coverage import class_dm  # noqa: E402

PROTOCOL_CLASSES = (("sa0", 0.0), ("sa1", 0.0), ("soft_abs", 0.3), ("soft_abs", 0.95), ("sign_flip", 0.0))
SEED_BASE = 20260821
E31_RECORD = "results/E3.1/20261220_0404"
SELF = "experiments/E5.1/independent/e51_check.py"
NEEDED = ["encoding", "fault", "delta", "t_rel", "theta0", "band", "fpr", "p1", "p1_lo", "p1_hi",
          "p1_model", "n90", "n_trials"]


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


class Report:
    def __init__(self):
        self.lines = []
        self.n_bad = 0
        self.n_ok = 0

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
    both_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)
    d = np.where(both_inf, 0.0, d)
    d = np.where(np.isnan(d), np.inf, d)
    return float(d.max()) if d.size else 0.0


def close(a, b, rtol, atol=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return False
    same_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    fin = np.isfinite(a) & np.isfinite(b)
    with np.errstate(invalid="ignore"):
        ok = np.abs(a - b) <= atol + rtol * np.maximum(np.abs(a), np.abs(b))
    return bool(np.all(same_inf | (fin & ok)))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label(kind, d):
    return f"{kind}_{d:g}"


# ---------------------------------------------------------------------------
# the quantities of the protocol
# ---------------------------------------------------------------------------


def residuals_f32(state, layout, X, t, cfg):
    """Checksum residual of the direct readout rounded to float32 (as E3.1), and s(t)."""
    M, _ = encodings.effective_matrix(state, layout, float(t), False, cfg)
    r = checksum.residuals(X @ M, layout).astype(np.float32).astype(np.float64)
    s = 1.0 / float(np.power(float(t), -float(state.ref_ratio.nu)))
    return r, s


def own_dm(enc, kind, d, state, layout, cfg, p, i, j, br, sg, L):
    """OFF-domain deviation of the logical matrix entry (i, j) under one class."""
    if enc == "b":
        cp = layout.pos_cols[j]
        cn = layout.neg_cols[j]
        if kind == "sign_flip":   # the pair swapped: dM = (g-(t) - g+(t)) - (g+(t) - g-(t))
            gp = state.g0[i, cp] * np.exp(-state.nu[i, cp] * L)
            gn = state.g0[i, cn] * np.exp(-state.nu[i, cn] * L)
            return -2.0 * (gp - gn)
        col = np.where(br == 0, cp, cn)
        sign_b = np.where(br == 0, 1.0, -1.0)
    else:
        col = j
        sign_b = 1.0
        if kind == "sign_flip":   # reprogrammed to -v with the same relative programming error
            g0 = state.g0[i, j]
            v = state.W[i, j]
            g_nom = p.g_off + p.slope_a * v
            g0_new = np.maximum((p.g_off - p.slope_a * v) * (g0 / g_nom), cfg.g0_floor)
            return (g0_new - g0) * np.exp(-state.nu[i, j] * L)
    g0 = state.g0[i, col]
    F = np.exp(-state.nu[i, col] * L)
    if kind == "soft_abs":
        return sign_b * (np.maximum(g0 + sg * d, cfg.g0_floor) - g0) * F
    if kind == "sa0":
        return sign_b * (cfg.g_min - g0 * F)
    if kind == "sa1":
        return sign_b * (cfg.g_max - g0 * F)
    raise ValueError(kind)


def regenerate_trials(enc, A, N, n_trials, t_grid, classes, cfg, e3, sig, m, c):
    si, mi, ci = e3.sigma_nu_grid.index(sig), e3.m_grid.index(m), e3.c_grid.index(c)
    rng = np.random.default_rng(np.random.SeedSequence([SEED_BASE, 19, ENC_ID[enc], si, mi, ci]))
    out = []
    for _kind, _d in classes:
        per_t = []
        for _t in t_grid:
            aa = rng.integers(0, A, n_trials)
            ii = rng.integers(0, cfg.R, n_trials)
            jj = rng.integers(0, cfg.C, n_trials)
            nn = rng.integers(0, N, n_trials)
            br = rng.integers(0, 2, n_trials)
            sg = np.where(rng.integers(0, 2, n_trials) == 0, 1.0, -1.0)
            per_t.append((aa, ii, jj, nn, br, sg))
        out.append(per_t)
    return out


def bootstrap_interval(enc, hits, trials, n_boot, level):
    """Percentile interval of p1 per (class, t) from regenerated array weights."""
    A = hits.shape[-1]
    rng = np.random.default_rng(np.random.SeedSequence([SEED_BASE, 29, ENC_ID[enc]]))
    Wt = np.empty((n_boot, A))
    for b in range(n_boot):
        Wt[b] = np.bincount(rng.integers(0, A, A), minlength=A)
    H = hits.astype(np.float64)
    T = trials.astype(np.float64)
    nc, nt = H.shape[:2]
    lo = np.empty((nc, nt))
    hi = np.empty((nc, nt))
    for ci in range(nc):
        for ti in range(nt):
            rep = (Wt @ H[ci, ti]) / (Wt @ T[ci, ti])
            lo[ci, ti] = np.percentile(rep, 100 * (1 - level) / 2)
            hi[ci, ti] = np.percentile(rep, 100 * (1 + level) / 2)
    return lo, hi


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="results/E5.1/<runstamp>")
    ap.add_argument("--arrays", default="all", help="evaluation arrays rebuilt for the hit check: 'all' or N")
    ap.add_argument("--e31", default=E31_RECORD, help="E3.1 record for R0")
    args = ap.parse_args()
    run = Path(args.run)
    run = (run if run.is_absolute() else Path.cwd() / run).resolve()
    e31_dir = Path(args.e31)
    e31_dir = (e31_dir if e31_dir.is_absolute() else ROOT / e31_dir).resolve()

    cfg, e3, e31, e51 = E1Config(), E3Config(), E31Config(), E51Config()
    p = physics_params(cfg)
    rep = Report()
    rep.head(f"R3 independent check of E5.1 part A, run {run.name} ({rel(run)})")
    rep.head("written from experiments/E5.1/E5_1_protocol.md (part A) and the frozen plan; the experiment code is not used")

    # ---------------- plan
    rep.head("")
    rep.head("[plan]")
    rep.check("E5_1_config: slice sigma_nu, m, c; encodings",
              f"{e51.sigma_nu:g}, {e51.m}, {e51.c}; {list(e51.encodings)}",
              e51.sigma_nu == 0.02 and e51.m == 16 and e51.c == 1 and tuple(e51.encodings) == ("a", "b"))
    rep.check("E5_1_config: classes and their order", f"{[label(k, d) for k, d in e51.classes]}",
              tuple(tuple(x) for x in e51.classes) == PROTOCOL_CLASSES)
    rep.check("E5_1_config: n_eval, n_trials, fault branch",
              f"{e51.n_eval}, {e51.n_trials}, {e51.fault_seed_branch}",
              e51.n_eval == 500 and e51.n_trials == 20000 and e51.fault_seed_branch == 19)
    rep.check("E5_1_config: bootstrap branch, replicates, level",
              f"{e51.branch_bootstrap}, {e51.n_boot}, {e51.ci_level:g}",
              e51.branch_bootstrap == 29 and e51.n_boot == 2000 and e51.ci_level == 0.95)
    t_proto = [10.0 ** k for k in range(9)]
    rep.check("E3_config: t/t0 = 10^0 ... 10^8, seed base, FPR0",
              f"{len(e3.t_rel_grid)} points, {e3.seed_base}, {e3.fpr0:g}",
              list(e3.t_rel_grid) == t_proto and e3.seed_base == SEED_BASE and e3.fpr0 == 0.01)
    rep.check("E3_config: grid indices of the slice (sigma, m, c)",
              f"{e3.sigma_nu_grid.index(0.02)}, {e3.m_grid.index(16)}, {e3.c_grid.index(1)}",
              (e3.sigma_nu_grid.index(0.02), e3.m_grid.index(16), e3.c_grid.index(1)) == (2, 1, 0))
    rep.check("E3_1_config: n_cal, N, branches (cal 15/16, eval 25/26)",
              f"{e31.n_cal}, {e31.n_mvm}, {e31.branch_cal_device}/{e31.branch_cal_inputs}, "
              f"{e31.branch_eval_device}/{e31.branch_eval_inputs}",
              e31.n_cal == 500 and e31.n_mvm == 2000 and (e31.branch_cal_device, e31.branch_cal_inputs,
                                                           e31.branch_eval_device, e31.branch_eval_inputs)
              == (15, 16, 25, 26))
    rep.check("E1_config: R = C = 128", f"{cfg.R}, {cfg.C}", cfg.R == 128 and cfg.C == 128)

    conf_path = run / "config.json"
    if not conf_path.exists():
        rep.check("config.json present", rel(conf_path), False)
        return finish(rep, run)
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    plan = conf.get("plan", {}) or {}
    smoke = bool(conf.get("cli_args", {}).get("smoke", plan.get("smoke", False)))
    pe51 = plan.get("e51", {}) or {}
    frozen = json.loads(json.dumps(dataclasses.asdict(e51)))
    tab_path, npz_path = run / "table.csv", run / "records" / "table.npz"
    if not (tab_path.exists() and npz_path.exists()):
        rep.check("table.csv and records/table.npz present", f"{rel(tab_path)}, {rel(npz_path)}", False)
        return finish(rep, run)
    with open(tab_path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        fields = rd.fieldnames or []
        rows = list(rd)
    rec = np.load(npz_path, allow_pickle=False)
    trials_col = sorted({int(float(r.get("n_trials") or -1)) for r in rows})
    n_trials = trials_col[0] if len(trials_col) == 1 else -1

    if smoke:
        A = int(pe51.get("n_eval", -1))
        n_cal = int(plan.get("n_cal", -1))
        N = int((plan.get("e9", {}) or {}).get("n_mvm", -1))
        n_boot = int(pe51.get("n_boot", -1))
        same_rest = all(pe51.get(k) == v for k, v in frozen.items() if k not in ("n_eval", "n_boot", "n_trials"))
        rep.check("config.json plan.e51: every value but the smoke sizes as frozen",
                  "slice, encodings, classes, seed branches, level", same_rest)
        rep.note("smoke run: reduced sizes",
                 f"n_eval {A}, n_cal {n_cal}, N {N}, n_trials {n_trials}, n_boot {n_boot}")
        rep.check("smoke run: config.json records the trial count used",
                  f"plan.e51.n_trials {pe51.get('n_trials')}, table.csv n_trials {n_trials}",
                  pe51.get("n_trials") == n_trials)
    else:
        A, n_cal, N, n_boot = e51.n_eval, int(plan.get("n_cal", e31.n_cal)), e31.n_mvm, e51.n_boot
        rep.check("config.json plan.e51 equals E5_1_config", "all fields", pe51 == frozen)
        rep.check("sizes used: n_eval, n_cal, N, n_trials, n_boot",
                  f"{A}, {n_cal}, {N}, {n_trials}, {n_boot}",
                  n_cal == e31.n_cal and n_trials == e51.n_trials)
    if min(A, n_cal, N, n_trials, n_boot) <= 0:
        rep.check("sizes readable from the run", f"n_eval {A}, n_cal {n_cal}, N {N}, n_trials {n_trials}", False)
        return finish(rep, run)

    # ---------------- files
    rep.head("")
    rep.head("[files]")
    rep.check("table.csv columns needed by the check", ", ".join(fields), all(f in fields for f in NEEDED))
    if not all(f in fields for f in NEEDED):
        return finish(rep, run)
    sig, m, c = e51.sigma_nu, e51.m, e51.c
    lam = c / m
    K = cfg.C // m
    t_grid = list(e3.t_rel_grid)
    T = len(t_grid)
    classes = list(e51.classes)
    tab = {}
    for r in rows:
        try:
            tab[(r["encoding"], r["fault"], float(r["delta"]), float(r["t_rel"]))] = r
        except (ValueError, TypeError):
            pass
    want = {(enc, k, float(d), t) for enc in e51.encodings for k, d in classes for t in t_grid}
    rep.check("table.csv: one row per (encoding, class, t)",
              f"{len(rows)} rows, {len(want)} expected, {len(want - set(tab))} missing",
              len(rows) == len(want) and set(tab) == want)
    keys = set(rec.files)
    need_keys = {"t_rel", "classes"} | {f"{e}_{q}" for e in e51.encodings
                                         for q in ("hits", "trials", "cnt", "theta0", "band", "mu_hat")}
    rep.check("records/table.npz: arrays present", f"{len(keys)} arrays, missing {sorted(need_keys - keys)}",
              need_keys <= keys)
    if set(tab) != want or not need_keys <= keys:
        return finish(rep, run)
    rep.check("records: t_rel = E3's grid, class labels in the protocol's order",
              f"{len(rec['t_rel'])} t; {[str(x) for x in rec['classes']]}",
              list(rec["t_rel"]) == t_grid and list(rec["classes"]) == [label(k, d) for k, d in classes])
    shapes_ok = all(rec[f"{e}_hits"].shape == (len(classes), T, A) and rec[f"{e}_trials"].shape == (len(classes), T, A)
                    and rec[f"{e}_cnt"].shape == (A, T, K) for e in e51.encodings)
    rep.check("records: hits, trials (classes, t, arrays); cnt (arrays, t, groups)",
              f"{rec['a_hits'].shape}, {rec['a_cnt'].shape}", shapes_ok)
    if not shapes_ok:
        return finish(rep, run)

    n_sample = A if str(args.arrays).lower() == "all" else min(int(args.arrays), A)
    e31_ok = (not smoke) and A <= e31.n_eval and N == e31.n_mvm and n_cal == e31.n_cal

    for enc in e51.encodings:
        rep.head("")
        rep.head(f"[encoding {enc}] n_eval {A}, n_cal {n_cal}, N {N}, K {K}, n_trials {n_trials}, "
                 f"n_boot {n_boot}, arrays rebuilt for the hits {n_sample}")
        sel_rows = [[tab[(enc, k, float(d), t)] for t in t_grid] for k, d in classes]

        # theta0 from the calibration ensemble
        pool = []
        for a in range(n_cal):
            state, layout, X = build_array(enc, sig, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs,
                                           cfg, e3, N)
            r0, s0 = residuals_f32(state, layout, X, 1.0, cfg)
            pool.append(np.abs(s0 * r0).ravel())
        theta0 = float(np.quantile(np.concatenate(pool), 1.0 - e3.fpr0))
        del pool
        th_tab = np.array([[float(r["theta0"]) for r in rr] for rr in sel_rows])
        rep.check("theta0: calibration ensemble, 99 % of |s r| at t0",
                  f"{theta0!r}; records {float(rec[f'{enc}_theta0'])!r}, table rel diff "
                  f"{rel_diff(th_tab, np.full_like(th_tab, theta0)):.1e}",
                  float(rec[f"{enc}_theta0"]) == theta0 and bool(np.all(th_tab == theta0)))

        # band and centering
        _, sd0 = model.r_moments(enc, m, 0.0, sig, p, True, lam_scale=c)
        band, mu_hat = np.empty(T), np.empty(T)
        for ti, t in enumerate(t_grid):
            mu_t, sd_t = model.r_moments(enc, m, float(np.log(t)), sig, p, True, lam_scale=c)
            band[ti] = theta0 * (sd_t / sd0)
            mu_hat[ti] = mu_t if enc == "a" else 0.0
        band_tab = np.array([[float(r["band"]) for r in rr] for rr in sel_rows])
        rep.check("band theta0 rho(t): records and table",
                  f"max rel diff {rel_diff(rec[f'{enc}_band'], band):.1e} / "
                  f"{rel_diff(band_tab, np.tile(band, (len(classes), 1))):.1e}",
                  close(rec[f"{enc}_band"], band, 1e-14) and close(band_tab, np.tile(band, (len(classes), 1)), 1e-14))
        rep.check("mu_hat(t): r_moments mean for a, 0 for b",
                  f"max |diff| {float(np.abs(rec[f'{enc}_mu_hat'] - mu_hat).max()):.1e}",
                  close(rec[f"{enc}_mu_hat"], mu_hat, 1e-14, 1e-17))

        # trials
        draws = regenerate_trials(enc, A, N, n_trials, t_grid, classes, cfg, e3, sig, m, c)
        tr_reg = np.stack([np.stack([np.bincount(draws[ci][ti][0], minlength=A) for ti in range(T)])
                           for ci in range(len(classes))])
        tr_rec = rec[f"{enc}_trials"]
        rep.check("trials per class, t and array (all arrays, regenerated)",
                  f"{tr_rec.size} values, {int(np.sum(tr_rec != tr_reg))} differ; sum per (class, t) "
                  f"{sorted(set(tr_rec.sum(axis=2).ravel().tolist()))}",
                  bool(np.array_equal(tr_rec, tr_reg)) and bool(np.all(tr_rec.sum(axis=2) == n_trials)))

        # rebuild the sample arrays: hits, band counts, residuals against E3.1's array_stats
        hits_rec = rec[f"{enc}_hits"]
        cnt_rec = rec[f"{enc}_cnt"]
        hits_own = np.zeros((len(classes), T, n_sample), np.int64)
        cnt_own = np.zeros((n_sample, T, K), np.int64)
        dm_same, dm_worst, n_tr_sample, u_same = True, 0.0, 0, True
        for a in range(n_sample):
            state, layout, X = build_array(enc, sig, m, c, a, e31.branch_eval_device, e31.branch_eval_inputs,
                                           cfg, e3, N)
            res = [residuals_f32(state, layout, X, t, cfg) for t in t_grid]
            if a < 3:   # the readout as E3.1 forms it
                st = array_stats(state, layout, X, t_grid, cfg, True, list(mu_hat))
                u_same &= all(np.array_equal(st[ti][0], res[ti][1] * res[ti][0]) for ti in range(T))
            for ti in range(T):
                r, s = res[ti]
                cnt_own[a, ti] = (np.abs(s * r - mu_hat[ti]) > band[ti]).sum(axis=0)
            for ci, (kind, d) in enumerate(classes):
                for ti, t in enumerate(t_grid):
                    aa, ii, jj, nn, br, sg = draws[ci][ti]
                    pick = aa == a
                    if not pick.any():
                        continue
                    L = float(np.log(t))
                    i, j, n_in = ii[pick], jj[pick], nn[pick]
                    dm = own_dm(enc, kind, d, state, layout, cfg, p, i, j, br[pick], sg[pick], L)
                    dm_ref = class_dm(enc, kind, d, state, layout, cfg, p, i, j, br[pick], sg[pick], L)
                    if not np.array_equal(dm, dm_ref):
                        dm_same = False
                        dm_worst = max(dm_worst, float(np.abs(dm - dm_ref).max()))
                    r, s = res[ti]
                    r1 = r[n_in, j // m] - lam * X[n_in, i] * dm
                    hits_own[ci, ti, a] = int((np.abs(s * r1 - mu_hat[ti]) > band[ti]).sum())
                    n_tr_sample += int(pick.sum())
        rep.check("class arithmetic written here = E5's class_dm",
                  f"{n_tr_sample} trials of the sample, max |diff| {dm_worst:.1e}", dm_same)
        rep.check("residuals s r = E3.1's array_stats (first 3 arrays)", f"{min(3, n_sample)} arrays x {T} t",
                  u_same)
        dh = hits_rec[:, :, :n_sample] != hits_own
        rep.check(f"hits per class, t and array, arrays 0 ... {n_sample - 1} (rebuilt)",
                  f"{n_tr_sample} trials, {int(hits_own.sum())} hits here vs {int(hits_rec[:, :, :n_sample].sum())}; "
                  f"{int(dh.sum())} of {dh.size} cells differ",
                  not dh.any())
        dc = cnt_rec[:n_sample] != cnt_own
        rep.check(f"fault-free band counts, arrays 0 ... {n_sample - 1} (rebuilt)",
                  f"{dc.size} values, {int(dc.sum())} differ", not dc.any())
        rep.check("records: 0 <= hits <= trials, 0 <= cnt <= N (all arrays)",
                  f"hits {int(hits_rec.min())} ... {int(hits_rec.max())}, cnt {int(cnt_rec.min())} ... "
                  f"{int(cnt_rec.max())}",
                  bool(np.all((hits_rec >= 0) & (hits_rec <= tr_reg))) and bool(np.all((cnt_rec >= 0) & (cnt_rec <= N))))

        # p1, the table's hit totals
        tot = hits_rec.sum(axis=2)
        p1_tab = np.array([[float(r["p1"]) for r in rr] for rr in sel_rows])
        nt_tab = np.array([[int(float(r["n_trials"])) for r in rr] for rr in sel_rows])
        p1_rec = tot / n_trials
        rep.check("p1 = sum of the per-array hits / trials",
                  f"{p1_tab.size} values, max |diff| {float(np.abs(p1_tab - p1_rec).max()):.1e}, "
                  f"hits x trials integral {bool(np.all(np.abs(p1_tab * n_trials - np.round(p1_tab * n_trials)) < 1e-6))}",
                  bool(np.all(p1_tab == p1_rec)) and bool(np.all(nt_tab == n_trials)))

        # bootstrap
        lo, hi = bootstrap_interval(enc, hits_rec, tr_reg, n_boot, e51.ci_level)
        lo_tab = np.array([[float(r["p1_lo"]) for r in rr] for rr in sel_rows])
        hi_tab = np.array([[float(r["p1_hi"]) for r in rr] for rr in sel_rows])
        rep.check(f"p1 interval: {n_boot} regenerated array-bootstrap replicates",
                  f"max rel diff lo {rel_diff(lo_tab, lo, 1e-12):.1e}, hi {rel_diff(hi_tab, hi, 1e-12):.1e}",
                  close(lo_tab, lo, 1e-12, 1e-15) and close(hi_tab, hi, 1e-12, 1e-15))

        # model p1 and N90
        pm = np.empty((len(classes), T))
        for ci, (kind, d) in enumerate(classes):
            for ti, t in enumerate(t_grid):
                L = float(np.log(t))
                dmv, dmw = model.fault_dm_nodes(enc, kind, float(d), L, sig, p)
                pm[ci, ti] = model.predict_p1(enc, m, L, sig, p, True, band[ti], dmv, dmw, lam_scale=c,
                                              mu_hat=(mu_hat[ti] if enc == "a" else 0.0))
        pm_tab = np.array([[fnum(r["p1_model"]) if fnum(r["p1_model"]) is not None else np.nan for r in rr]
                           for rr in sel_rows])
        rep.check("p1_model: model.predict_p1 at the band",
                  f"max rel diff {rel_diff(pm_tab, pm, 1e-15):.1e}", close(pm_tab, pm, 1e-12, 1e-15))
        with np.errstate(divide="ignore"):
            n90 = np.where((p1_rec > 0) & (p1_rec < 1), np.log(0.1) / np.log(1.0 - p1_rec), np.inf)
        n90_tab = np.array([[fnum(r["n90"]) if fnum(r["n90"]) is not None else np.nan for r in rr]
                            for rr in sel_rows])
        rep.check("N90 = ln 0.1 / ln(1 - p1)",
                  f"max rel diff {rel_diff(n90_tab, n90):.1e}, {int(np.isinf(n90).sum())} infinite",
                  close(n90_tab, n90, 1e-12))

        # fault-free rate
        fpr = cnt_rec.sum(axis=(0, 2)) / (A * N * K)
        fpr_tab = np.array([[float(r["fpr"]) for r in rr] for rr in sel_rows])
        rep.check("fault-free rate = stored band counts / (n_eval N K)",
                  f"{fpr.min():.4f} ... {fpr.max():.4f}, max rel diff "
                  f"{rel_diff(fpr_tab, np.tile(fpr, (len(classes), 1)), 1e-15):.1e}",
                  close(fpr_tab, np.tile(fpr, (len(classes), 1)), 1e-14, 1e-17))

        # R0 against E3.1
        tag = f"{enc}_s{sig:g}_m{m}_c{c}_ratio"
        f31 = e31_dir / "counts" / f"{tag}.npz"
        if not e31_ok:
            rep.note("R0 not applicable", f"smoke run (n_cal {n_cal}, N {N}; E3.1: {e31.n_cal}, {e31.n_mvm})")
        elif not f31.exists():
            rep.check("R0: E3.1 record present", rel(f31), False)
        else:
            d31 = np.load(f31, allow_pickle=False)
            th31 = float(d31["theta0"])
            rep.check("R0: theta0 = E3.1 (here, records)", f"{theta0!r}, E3.1 {th31!r} ({rel(f31)})",
                      theta0 == th31 and float(rec[f"{enc}_theta0"]) == th31)
            rep.check("R0: band = E3.1 f_band", f"max rel diff {rel_diff(rec[f'{enc}_band'], d31['f_band']):.1e}",
                      close(rec[f"{enc}_band"], d31["f_band"], 1e-14) and close(band, d31["f_band"], 1e-14))
            c31 = d31["cnt"][:A]
            ok31 = c31.shape == cnt_rec.shape and bool(np.array_equal(c31, cnt_rec))
            rep.check(f"R0: band counts of arrays 0 ... {A - 1} = E3.1",
                      f"{cnt_rec.size} values, {int(np.sum(c31 != cnt_rec)) if c31.shape == cnt_rec.shape else 'shape'} "
                      f"differ; rebuilt sample = E3.1 {bool(np.array_equal(cnt_own, d31['cnt'][:n_sample]))}",
                      ok31 and bool(np.array_equal(cnt_own, d31["cnt"][:n_sample])))

    # ---------------- run level
    rep.head("")
    rep.head("[run]")
    log_path = ROOT / "logs" / "E5.1" / f"E5.1_{run.name}.log"
    if log_path.exists():
        pat = re.compile(r"part A, t0, encoding (\w), (\S+) (\S+): p1 (\S+) \[(\S+), (\S+)\], model (\S+), N90 (\S+)")
        n_lines, bad = 0, 0
        for line in log_path.read_text(encoding="utf-8").splitlines():
            mm = pat.search(line)
            if not mm:
                continue
            n_lines += 1
            key = (mm.group(1), mm.group(2), float(mm.group(3)), 1.0)
            r = tab.get(key)
            if r is None:
                bad += 1
                continue
            vals = [float(mm.group(k)) for k in (4, 5, 6, 7)]
            ref = [float(r["p1"]), float(r["p1_lo"]), float(r["p1_hi"]), float(r["p1_model"])]
            bad += any(abs(v - q) > 0.5e-4 + 1e-12 for v, q in zip(vals, ref))
            n90_log, n90_r = float(mm.group(8)), float(r["n90"])
            bad += not (np.isinf(n90_log) and np.isinf(n90_r)) and abs(n90_log - n90_r) > 5e-4 * abs(n90_r)
        rep.check("part A lines of the run's log at t0 = table.csv",
                  f"{n_lines} lines, {bad} differ ({rel(log_path)})",
                  n_lines == len(e51.encodings) * len(classes) and bad == 0)
    else:
        rep.note("run's log not found", rel(log_path))
    hashes = present_names(conf.get("input_sha256", {}) or {})
    n_rec, bad_files = 0, []
    for name, h in hashes.items():
        if name == SELF or h is None:
            continue
        n_rec += 1
        if not same_version(ROOT, name, h):
            bad_files.append(name)
    rep.check("input files recorded in config.json: the files or a version of them in the history",
              f"{n_rec} files, {len(bad_files)} differ" + (f" ({', '.join(bad_files)})" if bad_files else ""),
              n_rec > 0 and not bad_files)
    if n_sample < A:
        rep.note("not rebuilt", f"hits of arrays {n_sample} ... {A - 1}: checked through their sums, bounds "
                                f"and the bootstrap intervals only")
    return finish(rep, run)


def finish(rep, run):
    verdict = "PASS" if rep.n_bad == 0 and rep.n_ok > 0 else "FAIL"
    rep.head("")
    rep.head(f"{verdict}: {rep.n_ok} checks ok, {rep.n_bad} mismatches")
    try:
        (run / "independent_check.txt").write_text("\n".join(rep.lines) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"report not written: {exc}", file=sys.stderr)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
