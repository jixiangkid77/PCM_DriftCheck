#!/usr/bin/env python3
"""Independent check of an E5.2 run (a time-aware sign reference for encoding c).

Usage, from the project root:

    python3 -B experiments/E5.2/independent/e52_check.py --run results/E5.2/<runstamp>

The check is written from experiments/E5.2/E5_2_protocol.md and the frozen plan
(E5_2_config, E5_config, E1_config) alone; the experiment code is not read
or imported. It

  1. checks the plan: the frozen parameters against the protocol, and the
     sizes the run records in config.json;
  2. rebuilds every flip ensemble from the protocol's seeds (devices from
     SeedSequence([20260821, 10, array, sigma index])), with the builder of
     encoding c that the protocol keeps unchanged (encodings.build), and
     cross-checks that builder on the first array of every sigma_nu against
     a draw-by-draw re-implementation of its documented sampling order;
  3. applies the four sign rules, implemented here from their definitions,
     at every t of the dense grid, counts flipped sign cells and contaminated
     groups, and compares the run's flip rates and contaminations with these
     counts exactly (in count space, see below);
  4. evaluates the closed-form model of the two deterministic thresholds,
     implemented here, and E5's model.p_flip_model for pcm_ref, and compares
     the run's model columns;
  5. recomputes t_c empirically (running maximum, interpolation in log t)
     and from the models (61 log-spaced points of [10^0, 10^8]);
  6. recomputes the binomial z of R2 and its Bonferroni gate;
  7. R0: compares the pcm_ref t_c with the values E5's log records
     (logs/E5/E5_20260830_0349.log) to four significant digits;
  8. compares the input hashes recorded in config.json with the current files.

One line per check (ok / MISMATCH, with numbers) goes to stdout and to
<run>/independent_check.txt; paths are written relative to the project root.
Exit code 0 on PASS, 1 otherwise.

Readings of the protocol where it leaves a choice:

  * sigma index: the position of sigma_nu in the protocol's list
    (0.005, 0.01, 0.02, 0.04), also in a smoke run that holds only some of
    them; array a = 0 ... n_flip - 1.
  * Sign cells: every sign cell of the array, data and checksum columns
    (R x (C + K) cells). A cell of programmed sign +1 (sign_true > 0) reads
    +1 when its conductance is strictly above the rule's threshold and -1
    otherwise; the cell is flipped when the read sign differs from the
    programmed one.
  * g_s(t) = g_s0 (t/t0)^(-nu_s) evaluated as g0 * t**(-nu); the reference
    cell of pcm_ref likewise; the ratio normalization of fixed_th_norm is
    s(t) = 1 / (t/t0)^(-nu_ref) of the array's ratio reference cell (the
    programming spread of that cell cancels in g_ref(t0) / g_ref(t)).
  * time_aware: mu_nu is the drift_model mean exponent at the two nominal
    levels 0.8 and 0.2 (no programming spread, no clip), th(t) =
    sqrt(0.8 t^(-mu_nu(0.8)) 0.2 t^(-mu_nu(0.2))), one value per t for every
    array.
  * Flip rate "averaged over arrays": every array has the same number of
    sign cells, so it equals the pooled share; contamination is the share of
    the n_flip K groups (m data columns and their checksum column, all R
    rows) with at least one flipped cell. Both are compared in count space:
    rate x denominator must lie within 1e-6 of the integer count rebuilt
    here, which resolves a single cell (the run may sum per-array means, a
    rounding difference of order 1e-16).
  * Deterministic-threshold model: programming spread on E5_2_config.n_eps
    uniform nodes (4001 in the protocol) over +-6 sigma_p with renormalized
    Gaussian weights (the convention of model._gauss_nodes),
    g0 = max(g_nom (1 + eps), g0_floor), the exponent
    clip(mu_nu(g0) + eta), eta ~ N(0, sigma_nu^2), integrated in closed form
    with the clip treated exactly (a high cell flips iff nu > ln(g0/th)/L,
    a low cell iff nu < ln(g0/th)/L); at t = t0 (L = 0) the flip is the
    indicator g0 <= th (high) or g0 > th (low). Model flip rate
    (p_hi + p_lo) / 2; contamination 1 - (1 - p_hi)^(n/2) (1 - p_lo)^(n/2),
    n = R (m + 1), evaluated as written (so values below about 1e-13 sit at
    the float resolution of 1 - p, as in E5's p_flip_model). Model columns
    are compared to a relative 1e-9 (absolute 1e-15 for values near 0).
  * t_c: threshold kappa FPR0 = 0.005; empirical t_c = exp(interp(thr,
    running maximum of the contamination, ln t)) when the last running
    maximum exceeds thr, else inf; model t_c the same interpolation on the
    model contamination at np.logspace(0, 8, 61), without a running maximum
    (E5's definition; the model curves are checked to be non-decreasing).
    No model t_c for fixed_th_norm. t_c values compared to a relative 1e-9.
  * R2: a point counts when the simulation has at least 20 flipped sign
    cells (E5's convention: observed count >= E5Config.min_events),
    n_cells = n_flip R (C + K); z = (sim - model) / sqrt(model (1 - model)
    / n_cells). The family is every counted point of both deterministic
    thresholds over every sigma_nu of the run (n points); the gate is
    |z| <= Phi^-1(1 - family_alpha / (2 n)) with family_alpha from
    E5_2_config (statistics.NormalDist().inv_cdf). The run's signed z_pflip
    is compared to a relative 1e-6 and must be blank exactly at the points
    that do not count; the gate printed in the run's log is compared to the
    value recomputed here to its printed precision.
  * R0: "to four significant digits" means Python's '%.4g' of the value
    equals the string in E5's log line 'flip sigma=...: t_c model X,
    empirical Y'; inf equals inf. The model t_c does not depend on the
    ensemble and is compared in every run; the empirical one only when the
    run has E5's ensemble (1600 arrays on the full dense grid).
  * Input hashes: every file whose sha256 config.json records (except this
    checker, which may postdate the run) must still have that hash.
  * Verdict: PASS means every recomputed quantity agrees with the run. The
    R2 gate is recomputed and its outcome printed on lines marked 'gate';
    its agreement with the R2 line of the run's log (verdict, max |z|, gate,
    number of points) is a check, so a gate that fails here and in the log
    alike does not by itself fail the check. R0 is a check (the pcm_ref
    numbers must reproduce E5's), as is the R0 verdict of the run's log.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

from pcm_drift import encodings, model  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E5_config import E5Config  # noqa: E402
from E5_2_config import E52Config  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402

PROTOCOL_SIGMAS = (0.005, 0.01, 0.02, 0.04)
PROTOCOL_RULES = ("pcm_ref", "fixed_th_raw", "fixed_th_norm", "time_aware")
DETERMINISTIC = ("fixed_th_raw", "time_aware")
SEED_BASE = 20260821
FLIP_BRANCH = 10
E5_LOG = "logs/E5/E5_20260830_0349.log"
SELF = "experiments/E5.2/independent/e52_check.py"
FLIP_FIELDS = ["sigma_nu", "t_rel", "rule", "pflip_sim", "contam_sim", "pflip_model",
               "contam_model", "n_cells", "n_groups", "z_pflip"]
TC_FIELDS = ["sigma_nu", "rule", "t_c_model", "t_c_empirical", "contam_sim_last", "pflip_sim_last"]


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
        line = f"  {name:<58s} {detail}  {'ok' if ok else 'MISMATCH'}"
        self.n_ok += bool(ok)
        self.n_bad += not ok
        self.lines.append(line)
        print(line, flush=True)
        return ok

    def note(self, name, detail):
        line = f"  {name:<58s} {detail}  note"
        self.lines.append(line)
        print(line, flush=True)

    def gate(self, name, detail, passed):
        """A protocol gate recomputed here: its outcome, not a comparison with the run."""
        line = f"  {name:<58s} {detail}  gate {'PASS' if passed else 'FAIL'}"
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
    if s == "":
        return None
    return float(s)


def rel_diff(a, b, floor=1e-300):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    with np.errstate(invalid="ignore"):
        d = np.where(both_inf, 0.0, np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), floor))
    d = np.where(np.isnan(d), np.inf, d)
    return float(d.max()) if d.size else 0.0


def close(a, b, rtol, atol=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return False
    same_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    fin = np.isfinite(a) & np.isfinite(b)
    with np.errstate(invalid="ignore"):
        ok_fin = np.abs(a - b) <= atol + rtol * np.maximum(np.abs(a), np.abs(b))
    return bool(np.all(same_inf | (fin & ok_fin)))


# ---------------------------------------------------------------------------
# physics written out from the protocol and drift_model's documented formulas
# ---------------------------------------------------------------------------


def mu_nu_own(g0, cfg):
    """Mean drift exponent, log-linear in g0 (drift_model's documented form)."""
    g0 = np.asarray(g0, dtype=float)
    frac = (np.log(g0) - np.log(cfg.g_min)) / (np.log(cfg.g_max) - np.log(cfg.g_min))
    return cfg.nu_hi + (cfg.nu_lo - cfg.nu_hi) * frac


def own_signmag_draws(sigma, si, a, cfg, m):
    """Encoding c of one flip array, drawn in the builder's documented order:
    weights, (1) spread on magnitude cells, (2) nu magnitude, (3) spread on
    sign cells, (4) nu sign, (5) ratio reference, (6) sign reference."""
    dev = np.random.default_rng(np.random.SeedSequence([SEED_BASE, FLIP_BRANCH, a, si]))
    W = np.clip(dev.normal(0.0, cfg.w_sigma, (cfg.R, cfg.C)), -1.0, 1.0)
    K = cfg.C // m
    V = W.reshape(cfg.R, K, m).sum(axis=2) / m
    vals = np.concatenate([W, V], axis=1)
    s_d = cfg.g_max - cfg.g_min
    mag_t = cfg.g_min + s_d * np.abs(vals)
    sign_true = np.where(vals >= 0.0, 1.0, -1.0)
    sign_t = np.where(sign_true > 0.0, cfg.sign_g_hi, cfg.sign_g_lo)

    def program(target):
        g = np.asarray(target, dtype=float)
        g = g * (1.0 + dev.normal(0.0, cfg.sigma_p, size=g.shape))
        return np.maximum(g, cfg.g0_floor)

    def nu_of(g0):
        nu = mu_nu_own(g0, cfg) + dev.normal(0.0, sigma, size=np.shape(g0))
        return np.clip(nu, cfg.nu_clip[0], cfg.nu_clip[1])

    g0 = program(mag_t)
    nu = nu_of(g0)
    sg0 = program(sign_t)
    snu = nu_of(sg0)
    rr_g0 = float(program(np.array(cfg.ref_g0)))
    rr_nu = float(nu_of(np.array(rr_g0)))
    rs_g0 = float(program(np.array(cfg.ref_g0)))
    rs_nu = float(nu_of(np.array(rs_g0)))
    return dict(g0=g0, nu=nu, sign_g0=sg0, sign_nu=snu, sign_true=sign_true,
                ref_ratio=(rr_g0, rr_nu), ref_sign=(rs_g0, rs_nu))


def time_aware_threshold(t, cfg):
    mu_hi = float(mu_nu_own(cfg.sign_g_hi, cfg))
    mu_lo = float(mu_nu_own(cfg.sign_g_lo, cfg))
    t = np.asarray(t, dtype=float)
    return np.sqrt(cfg.sign_g_hi * t ** (-mu_hi) * cfg.sign_g_lo * t ** (-mu_lo))


def rule_counts(state, t_arr, th_ta, cfg, m):
    """Flipped sign cells and contaminated groups per rule and t for one array."""
    C = cfg.C
    K = C // m
    R = cfg.R
    plus_true = state.sign_true > 0.0
    t_col = np.asarray(t_arr, float)[:, None, None]
    gs = state.sign_g0[None, :, :] * t_col ** (-state.sign_nu[None, :, :])   # (T, R, C+K)
    g_ref = np.array([state.ref_sign.g0 * t ** (-state.ref_sign.nu) for t in t_arr])
    s_t = np.array([1.0 / (t ** (-state.ref_ratio.nu)) for t in t_arr])
    reads = {
        "pcm_ref": gs > g_ref[:, None, None],
        "fixed_th_raw": gs > cfg.fixed_sign_th,
        "fixed_th_norm": s_t[:, None, None] * gs > cfg.fixed_sign_th,
        "time_aware": gs > np.asarray(th_ta)[:, None, None],
    }
    out = {}
    T = len(t_arr)
    for rule, plus in reads.items():
        fl = plus != plus_true[None, :, :]
        n_cells = fl.sum(axis=(1, 2))
        data_any = fl[:, :, :C].reshape(T, R, K, m).any(axis=(1, 3))
        ck_any = fl[:, :, C:C + K].any(axis=1)
        n_groups = (data_any | ck_any).sum(axis=1)
        out[rule] = (n_cells.astype(np.int64), n_groups.astype(np.int64))
    return out


def gauss_nodes(sd, span, n):
    x = np.linspace(-span * sd, span * sd, n)
    w = np.exp(-0.5 * (x / sd) ** 2)
    return x, w / w.sum()


try:
    from scipy.special import erfc as _erfc
except ImportError:          # the standard library's erfc, element by element
    _erfc = np.vectorize(math.erfc, otypes=[float])


def q_tail(z):
    """Standard normal upper tail."""
    return 0.5 * _erfc(np.asarray(z, dtype=float) / math.sqrt(2.0))


def deterministic_model(L, th, sigma, cfg, e52, m):
    """Closed-form flip probabilities of a deterministic threshold th at L = ln(t/t0)."""
    eps, w = gauss_nodes(cfg.sigma_p, e52.eps_sd_span, e52.n_eps)
    lo_c, hi_c = cfg.nu_clip

    def family(target, high):
        g0 = np.maximum(target * (1.0 + eps), cfg.g0_floor)
        if L == 0.0:
            ind = (g0 <= th) if high else (g0 > th)
            return float((w * ind).sum())
        mu = mu_nu_own(g0, cfg)
        thr = np.log(g0 / th) / L
        z = (thr - mu) / sigma
        if high:   # P(clip(mu + eta) > thr)
            pr = np.where(thr >= hi_c, 0.0, np.where(thr < lo_c, 1.0, q_tail(z)))
        else:      # P(clip(mu + eta) < thr)
            pr = np.where(thr <= lo_c, 0.0, np.where(thr > hi_c, 1.0, q_tail(-z)))
        return float((w * pr).sum())

    p_hi = family(cfg.sign_g_hi, True)
    p_lo = family(cfg.sign_g_lo, False)
    n_half = 0.5 * cfg.R * (m + 1)
    contam = 1.0 - (1.0 - p_hi) ** n_half * (1.0 - p_lo) ** n_half
    return 0.5 * (p_hi + p_lo), contam


def model_curve(rule, t_list, sigma, cfg, e52, p, m):
    """(flip rate, contamination) of the rule's model at each t; None for fixed_th_norm."""
    if rule == "fixed_th_norm":
        return None
    pf, ct = [], []
    for t in t_list:
        L = float(np.log(t))
        if rule == "pcm_ref":
            d = model.p_flip_model(L, sigma, p, m=m)
            pf.append(d["p_flip"])
            ct.append(d["contamination"])
        else:
            th = cfg.fixed_sign_th if rule == "fixed_th_raw" else float(time_aware_threshold(t, cfg))
            a, b = deterministic_model(L, th, sigma, cfg, e52, m)
            pf.append(a)
            ct.append(b)
    return np.array(pf), np.array(ct)


def t_c_of(curve, t_list, thr):
    curve = np.asarray(curve, float)
    if curve[-1] > thr:
        return float(np.exp(np.interp(thr, curve, np.log(np.asarray(t_list, float)))))
    return float("inf")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="results/E5.2/<runstamp>")
    args = ap.parse_args()
    run = Path(args.run)
    if not run.is_absolute():
        run = (Path.cwd() / run)
    run = run.resolve()

    cfg, e5, e52 = E1Config(), E5Config(), E52Config()
    p = physics_params(cfg)
    m = e5.m
    thr = e5.kappa * e5.fpr0
    rep = Report()
    rep.head(f"R3 independent check of E5.2 run {run.name} ({rel(run)})")
    rep.head("written from experiments/E5.2/E5_2_protocol.md and the frozen plan; the experiment code is not used")

    # ---------------- plan
    rep.head("")
    rep.head("[plan]")
    rep.check("E5_2_config: rules, n_eps, eps_sd_span, n_tc_grid, family_alpha",
              f"{list(e52.rules)}, {e52.n_eps}, {e52.eps_sd_span:g}, {e52.n_tc_grid}, {e52.family_alpha:g}",
              tuple(e52.rules) == PROTOCOL_RULES and e52.n_eps == 4001 and e52.eps_sd_span == 6.0
              and e52.n_tc_grid == 61 and e52.family_alpha == 0.01)
    rep.check("E5_config: sigma_nu grid, arrays, seed branch, m",
              f"{list(e5.flip_sigma_grid)}, {e5.n_arrays_flip}, {e5.flip_seed_branch}, {e5.m}",
              tuple(e5.flip_sigma_grid) == PROTOCOL_SIGMAS and e5.n_arrays_flip == 1600
              and e5.flip_seed_branch == FLIP_BRANCH and e5.m == 16)
    rep.check("E5_config: kappa FPR0, R2 events (observed flips)",
              f"{e5.kappa:g} x {e5.fpr0:g} = {thr:g}; {e5.min_events}",
              e5.kappa == 0.5 and e5.fpr0 == 0.01 and e5.min_events == 20)
    dense_proto = [10.0 ** (k / 2.0) for k in range(17)]
    rep.check("E1_config: R = C = 128, sign levels, ref, fixed th, seed",
              f"{cfg.R}, {cfg.C}; {cfg.sign_g_hi:g}/{cfg.sign_g_lo:g}; {cfg.ref_g0:g}; "
              f"{cfg.fixed_sign_th:g}; {cfg.seed_base}",
              cfg.R == 128 and cfg.C == 128 and cfg.sign_g_hi == 0.8 and cfg.sign_g_lo == 0.2
              and cfg.ref_g0 == 0.5 and cfg.fixed_sign_th == 0.5 and cfg.seed_base == SEED_BASE)
    rep.check("E1_config: dense grid t/t0 = 10^(k/2), k = 0 ... 16",
              f"{len(cfg.t_rel_grid_dense)} points, max rel diff {rel_diff(cfg.t_rel_grid_dense, dense_proto):.1e}",
              len(cfg.t_rel_grid_dense) == 17 and close(cfg.t_rel_grid_dense, dense_proto, 1e-15))

    conf_path = run / "config.json"
    if not conf_path.exists():
        rep.check("config.json present", rel(conf_path), False)
        return finish(rep, run)
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    smoke = bool(conf.get("cli_args", {}).get("smoke", False))
    rep.check("config.json: config section equals E5_2_config",
              "rules, n_eps, family_alpha, eps_sd_span, n_tc_grid",
              conf.get("config") == json.loads(json.dumps(dataclasses.asdict(e52))))
    n_flip = int(conf.get("n_flip", -1))
    sigmas = [float(s) for s in conf.get("sigmas", [])]
    t_dense = [float(t) for t in conf.get("t_dense", [])]
    rep.check("config.json: dense time grid as the protocol",
              f"{len(t_dense)} points, max rel diff {rel_diff(t_dense, dense_proto) if len(t_dense) == 17 else float('inf'):.1e}",
              len(t_dense) == 17 and close(t_dense, dense_proto, 1e-15))
    sig_ok = all(s in PROTOCOL_SIGMAS for s in sigmas) and len(sigmas) > 0 \
        and sigmas == sorted(sigmas, key=PROTOCOL_SIGMAS.index)
    if smoke:
        rep.check("config.json: sigma_nu values are among the protocol's", f"{sigmas}", sig_ok)
        rep.note("smoke run: reduced plan", f"{n_flip} flip arrays per sigma_nu, sigma_nu {sigmas}")
    else:
        rep.check("config.json: 1600 flip arrays for each of the four sigma_nu",
                  f"{n_flip} arrays, sigma_nu {sigmas}",
                  n_flip == 1600 and tuple(sigmas) == PROTOCOL_SIGMAS)
    if n_flip <= 0 or not sig_ok or len(t_dense) == 0:
        rep.check("plan usable for the rebuild", f"n_flip {n_flip}, sigma_nu {sigmas}", False)
        return finish(rep, run)

    # ---------------- outputs
    rep.head("")
    rep.head("[files]")
    fr_path, tc_path = run / "flip_rate.csv", run / "t_c.csv"
    ok_files = fr_path.exists() and tc_path.exists()
    rep.check("flip_rate.csv and t_c.csv present", f"{rel(fr_path)}, {rel(tc_path)}", ok_files)
    if not ok_files:
        return finish(rep, run)
    with open(fr_path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        fr_fields = rd.fieldnames
        fr_rows = list(rd)
    with open(tc_path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        tc_fields = rd.fieldnames
        tc_rows = list(rd)
    rep.check("flip_rate.csv columns", ", ".join(fr_fields or []), fr_fields == FLIP_FIELDS)
    rep.check("t_c.csv columns", ", ".join(tc_fields or []), tc_fields == TC_FIELDS)
    fr = {}
    dup = 0
    for r in fr_rows:
        try:
            key = (float(r["sigma_nu"]), r["rule"], float(r["t_rel"]))
        except (KeyError, ValueError, TypeError):
            dup += 1
            continue
        dup += key in fr
        fr[key] = r
    want = {(s, rule, t) for s in sigmas for rule in PROTOCOL_RULES for t in t_dense}
    rep.check("flip_rate.csv: one row per (sigma_nu, rule, t)",
              f"{len(fr_rows)} rows, {len(want)} expected, {len(want - set(fr))} missing, "
              f"{len(set(fr) - want)} extra, {dup} duplicate or unreadable",
              len(fr_rows) == len(want) and set(fr) == want and dup == 0)
    tc = {}
    for r in tc_rows:
        try:
            tc[(float(r["sigma_nu"]), r["rule"])] = r
        except (KeyError, ValueError, TypeError):
            pass
    want_tc = {(s, rule) for s in sigmas for rule in PROTOCOL_RULES}
    rep.check("t_c.csv: one row per (sigma_nu, rule)",
              f"{len(tc_rows)} rows, {len(want_tc)} expected",
              len(tc_rows) == len(want_tc) and set(tc) == want_tc)
    if set(fr) != want or set(tc) != want_tc:
        return finish(rep, run)

    # ---------------- E5's t_c from its log
    e5_tc = {}
    e5_log = ROOT / E5_LOG
    if e5_log.exists():
        for line in e5_log.read_text(encoding="utf-8").splitlines():
            mm = re.search(r"flip sigma=([0-9.eE+-]+): t_c model (\S+), empirical (\S+) \(", line)
            if mm:
                e5_tc[float(mm.group(1))] = (mm.group(2).rstrip(","), mm.group(3).rstrip(","))
    th_ta = time_aware_threshold(t_dense, cfg)
    n_cells_tot = n_flip * cfg.R * (cfg.C + cfg.C // m)
    n_groups_tot = n_flip * (cfg.C // m)
    tfine = np.logspace(0, 8, e52.n_tc_grid)
    r2_points, r2_zmax, r2_bad = 0, 0.0, 0
    r2_store = []
    r0_ok = [True]

    for sigma in sigmas:
        si = PROTOCOL_SIGMAS.index(sigma)
        rep.head("")
        rep.head(f"[sigma_nu {sigma:g}] sigma index {si}, {n_flip} arrays, {len(t_dense)} times, "
                 f"{n_cells_tot} sign cells, {n_groups_tot} groups")

        # builder cross-check on array 0
        own = own_signmag_draws(sigma, si, 0, cfg, m)
        dev = np.random.default_rng(np.random.SeedSequence([SEED_BASE, FLIP_BRANCH, 0, si]))
        W = np.clip(dev.normal(0.0, cfg.w_sigma, (cfg.R, cfg.C)), -1.0, 1.0)
        st0, lay0 = encodings.build("c", W, m, sigma, dev, cfg)
        same = (np.array_equal(own["sign_g0"], st0.sign_g0) and np.array_equal(own["sign_nu"], st0.sign_nu)
                and np.array_equal(own["sign_true"], st0.sign_true) and np.array_equal(own["g0"], st0.g0)
                and np.array_equal(own["nu"], st0.nu)
                and own["ref_ratio"] == (st0.ref_ratio.g0, st0.ref_ratio.nu)
                and own["ref_sign"] == (st0.ref_sign.g0, st0.ref_sign.nu))
        dmax = max(float(np.abs(own["sign_g0"] - st0.sign_g0).max()),
                   float(np.abs(own["sign_nu"] - st0.sign_nu).max()))
        rep.check("array 0: own draws of the documented order = encodings.build",
                  f"sign cells, magnitude cells, both reference cells; max |diff| {dmax:.1e}", same)

        # rebuild the ensemble and count
        cells = {r: np.zeros(len(t_dense), np.int64) for r in PROTOCOL_RULES}
        groups = {r: np.zeros(len(t_dense), np.int64) for r in PROTOCOL_RULES}
        layout_ok = True
        for a in range(n_flip):
            dev = np.random.default_rng(np.random.SeedSequence([SEED_BASE, FLIP_BRANCH, a, si]))
            W = np.clip(dev.normal(0.0, cfg.w_sigma, (cfg.R, cfg.C)), -1.0, 1.0)
            state, layout = encodings.build("c", W, m, sigma, dev, cfg)
            layout_ok &= (layout.K == cfg.C // m and state.sign_g0.shape == (cfg.R, cfg.C + layout.K))
            cnt = rule_counts(state, t_dense, th_ta, cfg, m)
            for rule in PROTOCOL_RULES:
                cells[rule] += cnt[rule][0]
                groups[rule] += cnt[rule][1]
        rep.check("layout: K = C/m groups, R x (C + K) sign cells", f"K {cfg.C // m}", layout_ok)

        for rule in PROTOCOL_RULES:
            rows = [fr[(sigma, rule, t)] for t in t_dense]
            nc = np.array([int(float(r["n_cells"])) for r in rows])
            ng = np.array([int(float(r["n_groups"])) for r in rows])
            pf_run = np.array([fnum(r["pflip_sim"]) for r in rows], float)
            ct_run = np.array([fnum(r["contam_sim"]) for r in rows], float)
            rep.check(f"{rule}: n_cells, n_groups columns",
                      f"{n_cells_tot}, {n_groups_tot}",
                      bool(np.all(nc == n_cells_tot) and np.all(ng == n_groups_tot)))
            dc = np.abs(pf_run * n_cells_tot - cells[rule])
            dg = np.abs(ct_run * n_groups_tot - groups[rule])
            rep.check(f"{rule}: flipped sign cells (rate x n_cells)",
                      f"{len(t_dense)} t, counts {int(cells[rule][0])} ... {int(cells[rule][-1])}, "
                      f"max |diff| {np.nanmax(dc) if dc.size else 0:.1e} cells",
                      bool(np.all(dc < 1e-6)))
            rep.check(f"{rule}: contaminated groups (share x n_groups)",
                      f"{len(t_dense)} t, counts {int(groups[rule][0])} ... {int(groups[rule][-1])}, "
                      f"max |diff| {np.nanmax(dg) if dg.size else 0:.1e} groups",
                      bool(np.all(dg < 1e-6)))

            # model columns
            cur = model_curve(rule, t_dense, sigma, cfg, e52, p, m)
            pm_run = [fnum(r["pflip_model"]) for r in rows]
            cm_run = [fnum(r["contam_model"]) for r in rows]
            if cur is None:
                rep.check(f"{rule}: no model (columns blank)", f"{len(rows)} rows",
                          all(v is None for v in pm_run + cm_run))
            else:
                pm, cm = cur
                okm = None not in pm_run and None not in cm_run
                if okm:
                    okm = close(pm_run, pm, 1e-9, 1e-15) and close(cm_run, cm, 1e-9, 1e-15)
                src = "E5's model.p_flip_model" if rule == "pcm_ref" else f"closed form, {e52.n_eps} spread nodes"
                rep.check(f"{rule}: model flip rate and contamination ({src})",
                          f"max rel diff {rel_diff([v if v is not None else np.nan for v in pm_run], pm, 1e-15):.1e}"
                          f" / {rel_diff([v if v is not None else np.nan for v in cm_run], cm, 1e-15):.1e}",
                          okm)

            # R2 binomial z
            z_run = [fnum(r["z_pflip"]) for r in rows]
            if rule in DETERMINISTIC:
                pm, _ = cur
                pf_sim = cells[rule] / n_cells_tot
                countable = cells[rule] >= e5.min_events
                z = np.full(len(t_dense), np.nan)
                se = np.sqrt(pm * (1.0 - pm) / n_cells_tot)
                z[countable] = (pf_sim[countable] - pm[countable]) / se[countable]
                blank_run = np.array([v is None for v in z_run])
                differ = np.flatnonzero(blank_run == countable)   # blank where counted, or the reverse
                zr = np.array([np.nan if v is None else v for v in z_run])
                both = countable & ~blank_run
                val_ok = differ.size == 0 and close(zr[both], z[both], 1e-6, 1e-9)
                zmax = float(np.max(np.abs(z[countable]))) if countable.any() else 0.0
                detail = (f"max |z| {zmax:.3f}, max rel diff "
                          f"{rel_diff(zr[both], z[both], 1e-12) if both.any() else 0.0:.1e}")
                if differ.size:
                    detail += "; counted differently at " + ", ".join(
                        f"t/t0 {t_dense[i]:.4g} ({int(cells[rule][i])} observed flips, model "
                        f"{pm[i] * n_cells_tot:.2f} expected, run z {'blank' if blank_run[i] else f'{zr[i]:.3g}'})"
                        for i in differ)
                rep.check(f"{rule}: z_pflip at the {int(countable.sum())} countable points", detail, val_ok)
                r2_store.append((sigma, rule, list(t_dense), z, countable))
                r2_points += int(countable.sum())
                r2_zmax = max(r2_zmax, zmax)
            else:
                rep.check(f"{rule}: z_pflip blank (not a deterministic threshold)", f"{len(rows)} rows",
                          all(v is None for v in z_run))

            # t_c
            row_tc = tc[(sigma, rule)]
            contam = groups[rule] / n_groups_tot
            cs = np.maximum.accumulate(contam)
            tc_emp = t_c_of(cs, t_dense, thr)
            tce_run = fnum(row_tc["t_c_empirical"])
            tce_run = float("inf") if tce_run is None else tce_run
            rep.check(f"{rule}: t_c empirical (running maximum, log t)",
                      f"here {tc_emp:.10g}, run {tce_run:.10g}", close([tce_run], [tc_emp], 1e-9))
            tcm_run = fnum(row_tc["t_c_model"])
            if rule == "fixed_th_norm":
                rep.check(f"{rule}: no model t_c (blank)", f"{row_tc['t_c_model']!r}", tcm_run is None)
                tc_mod = None
            else:
                _, cmf = model_curve(rule, tfine, sigma, cfg, e52, p, m)
                mono = bool(np.all(np.diff(cmf) >= 0.0))
                tc_mod = t_c_of(cmf, tfine, thr)
                tcm = float("inf") if tcm_run is None else tcm_run
                rep.check(f"{rule}: t_c model ({e52.n_tc_grid} log points, curve monotone {mono})",
                          f"here {tc_mod:.10g}, run {tcm:.10g}", close([tcm], [tc_mod], 1e-9) and mono)
            last_ok = close([fnum(row_tc["contam_sim_last"])], [contam[-1]], 1e-12, 1e-15) and close(
                [fnum(row_tc["pflip_sim_last"])], [cells[rule][-1] / n_cells_tot], 1e-12, 1e-15)
            rep.check(f"{rule}: contamination and flip rate at the last t", f"{contam[-1]:.6g}, "
                      f"{cells[rule][-1] / n_cells_tot:.6g}", last_ok)

            # R0
            if rule == "pcm_ref":
                ref = e5_tc.get(sigma)
                if ref is None:
                    r0_ok[0] = False
                    rep.check("R0: E5's log has t_c for this sigma_nu", rel(e5_log), False)
                else:
                    mine_m = f"{tc_mod:.4g}"
                    run_m = f"{(float('inf') if tcm_run is None else tcm_run):.4g}"
                    r0_ok[0] &= mine_m == ref[0]
                    rep.check("R0: pcm_ref t_c model = E5's log (4 significant digits)",
                              f"here {mine_m}, run {run_m}, E5 {ref[0]}", mine_m == ref[0] and run_m == ref[0])
                    full_ens = n_flip == e5.n_arrays_flip and len(t_dense) == 17
                    if full_ens:
                        mine_e = f"{tc_emp:.4g}"
                        run_e = f"{tce_run:.4g}"
                        r0_ok[0] &= mine_e == ref[1]
                        rep.check("R0: pcm_ref t_c empirical = E5's log (4 significant digits)",
                                  f"here {mine_e}, run {run_e}, E5 {ref[1]}", mine_e == ref[1] and run_e == ref[1])
                    else:
                        rep.note("R0: empirical t_c not comparable", f"{n_flip} arrays (E5: {e5.n_arrays_flip})")

    # ---------------- run-level verdicts and provenance
    rep.head("")
    rep.head("[run]")
    z_gate = NormalDist().inv_cdf(1.0 - e52.family_alpha / (2.0 * r2_points)) if r2_points else float("inf")
    for sigma, rule, ts, z, countable in r2_store:
        out = countable & (np.abs(np.nan_to_num(z)) > z_gate)
        zmax = float(np.max(np.abs(z[countable]))) if countable.any() else 0.0
        r2_bad += int(out.sum())
        rep.gate(f"{rule}, sigma_nu {sigma:g}: R2 |z| <= {z_gate:.3f}",
                 f"{int(countable.sum())} points, max |z| {zmax:.3f}, {int(out.sum())} outside"
                 + ("" if not out.any() else " at t/t0 " + ", ".join(
                     f"{ts[i]:.4g} (z {z[i]:+.2f})" for i in np.flatnonzero(out))),
                 not out.any())
    rep.gate("R2 over all deterministic-threshold points",
             f"{r2_points} points, max |z| {r2_zmax:.3f}, Bonferroni gate {z_gate:.4f} "
             f"(family-wise {e52.family_alpha:g}), {r2_bad} outside", r2_bad == 0)
    log_path = ROOT / "logs" / "E5.2" / f"E5.2_{run.name}.log"
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8")
        mm = re.search(r"R2 .*?: (\d+) points, max \|z\| ([0-9.eE+-]+) \((?:Bonferroni )?gate "
                       r"([0-9.eE+-]+|inf)[^)]*\): (PASS|FAIL)", text)
        if mm:
            n_log, z_log, g_log, v_log = int(mm.group(1)), float(mm.group(2)), float(mm.group(3)), mm.group(4)
            g_ok = (np.isinf(g_log) and np.isinf(z_gate)) or abs(g_log - z_gate) <= 0.006 + 1e-3 * abs(z_gate)
            rep.check("R2 line of the run's log: verdict, max |z|, gate, points",
                      f"log {v_log}, {z_log:g}, {g_log:g}, {n_log}; here {'PASS' if r2_bad == 0 else 'FAIL'}, "
                      f"{r2_zmax:.3f}, {z_gate:.4f}, {r2_points}",
                      n_log == r2_points and abs(z_log - r2_zmax) <= 0.006 + 1e-3 * r2_zmax and g_ok
                      and (v_log == "PASS") == (r2_bad == 0))
        else:
            rep.check("R2 line of the run's log", rel(log_path), False)
        r0_lines = re.findall(r"R0 reproduction of E5's t_c: (\S+)", text)
        if r0_lines and not smoke:
            rep.check("R0 line of the run's log agrees", f"log {r0_lines[-1]}; here {'PASS' if r0_ok[0] else 'FAIL'}",
                      (r0_lines[-1] == "PASS") == r0_ok[0])
    else:
        rep.note("run's log not found", rel(log_path))
    hashes = conf.get("input_sha256", {}) or {}
    n_rec, bad = 0, []
    for name, h in hashes.items():
        if name == SELF or h is None:
            continue
        n_rec += 1
        f = ROOT / name
        if not f.exists() or sha256(f) != h:
            bad.append(name)
    rep.check("input files recorded in config.json unchanged since the run",
              f"{n_rec} files, {len(bad)} differ" + (f" ({', '.join(bad)})" if bad else ""),
              n_rec > 0 and not bad)
    return finish(rep, run)


def finish(rep, run):
    verdict = "PASS" if rep.n_bad == 0 and rep.n_ok > 0 else "FAIL"
    rep.head("")
    rep.head(f"{verdict}: {rep.n_ok} checks ok, {rep.n_bad} mismatches")
    if rep.gates_failed:
        curves = [g for g in rep.gates_failed if not g.startswith("R2 over all")]
        rep.head(f"protocol gate R2 fails as recomputed here ({len(curves)} curves: {'; '.join(curves)}); "
                 "the verdict above is the agreement of the run with the recomputation")
    try:
        (run / "independent_check.txt").write_text("\n".join(rep.lines) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"report not written: {exc}", file=sys.stderr)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
