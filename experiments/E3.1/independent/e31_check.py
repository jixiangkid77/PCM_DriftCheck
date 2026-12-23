#!/usr/bin/env python3
"""E3.1 check R3: independent rebuild and recomputation of an E3.1 run.

Written from experiments/E3.1/E3_1_protocol.md and the library only.

Part 1, every configuration of the run, from counts/<configuration>.npz:
  - rho and the band from the model, theta0 against both CSV files;
  - the stored cells against the stored counts at the band;
  - pooled rate, array alarm rate, group and array spread, the system-level
    alarm statistics, frozen share and its array part from the stored counts
    and sums, against fpr_scale.csv (and main_first_arrays.csv for the main
    configuration);
  - every bootstrap replicate (q*, two-stage pooled rate and array alarm
    rate, evaluation-only pooled rate), every jackknife value, and all
    intervals (BCa, percentile, evaluation-only BCa, theta0), the rate at the
    in-sample theta0, the E3 gate flag and the range of q*.

Part 2, the three configurations named in R3, rebuilt from the seeds:
  - the calibration ensemble, theta0 and the calibration histograms;
  - all evaluation arrays (or the first --n-eval-check): exceedances,
    alarmed inferences, sums of the signed statistic and of its square, the
    stored histogram cells, the in-sample theta0, and all aggregates.

R5: the two-stage intervals at t0 above and below FPR0 with their binomial
tails, compared with the "coverage at t0" line of the run log when it is found
(logs/E3.1/E3.1_<runstamp>.log, or --log).

Run from the project root:

    python experiments/E3.1/independent/e31_check.py --run results/E3.1/<runstamp>

Exit status 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import re
import sys
import time
from math import comb, log
from pathlib import Path
from statistics import NormalDist

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((_ROOT / "experiments").glob("E*"))]

from pcm_drift import checksum, encodings, model  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402

# Fixed by the protocol.
SEED_BASE = 20260821
BR_CAL_DEV, BR_CAL_IN, BR_EVAL_DEV, BR_EVAL_IN, BR_BOOT = 15, 16, 25, 26, 27
FPR0 = 0.01
LEVEL = 1.0 - FPR0
ENC_ID = {"a": 0, "b": 1}
SIGMA_GRID = (0.005, 0.01, 0.02, 0.04)
M_GRID = (8, 16, 32)
C_GRID = (1, 2, 3)
MAIN = ("b", 0.02, 16, 1, True)
R3_CONFS = [MAIN, ("b", 0.04, 8, 3, True), ("a", 0.02, 16, 1, True)]
N_EDGES, CENTER = 2049, 1024  # thresholds e_0 ... e_2048, e_1024 = 1
GATE, GATE_HI_SIGMA_ON = (0.005, 0.02), (0.003, 0.04)
WINDOW_MIN = (0.9, 1.1)

TOL = 1e-12  # theta0, band, sums, replicates, jackknife, intervals
TOL_AGG = 1e-12  # aggregates against the CSV files
TOL_EDGE = 1e-15  # ln e_j against the stored edges

PHI, PHI_INV = NormalDist().cdf, NormalDist().inv_cdf
Z_BOUNDS = (PHI_INV(0.025), PHI_INV(0.975))

AGG_KEYS = ["fpr", "array_alarm", "group_never", "group_p50", "group_p90", "group_p99",
            "group_max", "group_above_10", "group_above_50", "array_p50", "array_p90",
            "array_max", "array_any_p50", "array_any_p90", "array_any_max",
            "array_any_above_50", "array_alarm_indep", "array_alarm_union", "frozen_share",
            "frozen_array_part"]
SHORT = ["pooled", "arr_alarm", "g_never", "g_p50", "g_p90", "g_p99", "g_max", "g_gt10",
         "g_gt50", "a_p50", "a_p90", "a_max", "any_p50", "any_p90", "any_max", "any_gt50",
         "alarm_ind", "alarm_uni", "frozen", "frz_arr"]
INTERVAL_KEYS = ["fpr_ci_lo", "fpr_ci_hi", "fpr_pct_lo", "fpr_pct_hi", "fpr_eval_lo",
                 "fpr_eval_hi", "array_alarm_ci_lo", "array_alarm_ci_hi", "fpr_insample"]


def protocol_configurations():
    confs = [("b", s, m, c, True) for s in SIGMA_GRID for m in M_GRID for c in C_GRID]
    confs.append(("b", 0.02, 16, 1, False))
    confs += [("a", s, 16, 1, True) for s in SIGMA_GRID]
    return confs


def conf_name(conf) -> str:
    enc, sig, m, c, ratio = conf
    return f"{enc}_s{sig}_m{m}_c{c}_{'ratio' if ratio else 'direct'}"


def log_edges() -> np.ndarray:
    le = np.linspace(np.log(0.25), np.log(4.0), N_EDGES)
    le[CENTER] = 0.0
    return le


# ---------------------------------------------------------------------------
# comparisons
# ---------------------------------------------------------------------------


class Report:
    """Collects the comparison lines and failures of one configuration."""

    def __init__(self, name: str):
        self.name, self.fails = name, []

    def line(self, label: str, ok: bool, text: str = ""):
        print(f"  {label:<46} {text}  {'ok' if ok else 'MISMATCH'}")
        if not ok:
            self.fails.append(label)
        return ok

    def rel(self, label: str, pairs, tol: float, scales=None):
        """Largest relative difference over (mine, run) pairs; a zero in the run
        must be matched exactly. scales, if given, replace |run| per pair."""
        worst, where = 0.0, ""
        for k, (mine, run) in enumerate(pairs):
            mine, run = np.asarray(mine, dtype=float), np.asarray(run, dtype=float)
            if mine.shape != run.shape:
                return self.line(label, False, f"shape {run.shape} in the run, {mine.shape} mine")
            d = np.abs(mine - run)
            s = np.abs(run) if scales is None else np.asarray(scales[k], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(d == 0, 0.0, d / s)
            r = np.where(np.isnan(mine) != np.isnan(run), np.inf, np.nan_to_num(r, nan=0.0))
            if r.size and r.max() > worst:
                worst = float(r.max())
                pos = tuple(int(i) for i in np.unravel_index(int(np.argmax(r)), r.shape))
                where = f" (pair {k}, at {pos}: mine {float(mine[pos])!r}, run {float(run[pos])!r})"
        ok = worst <= tol
        return self.line(label, ok, f"max rel diff {worst:.1e}" + ("" if ok else where))

    def exact(self, label: str, mine, run):
        mine, run = np.asarray(mine), np.asarray(run)
        if mine.shape != run.shape:
            return self.line(label, False, f"shape {run.shape} in the run, {mine.shape} mine")
        nd = int(np.count_nonzero(mine != run))
        text = f"{mine.size} values, {nd} differ"
        if nd:
            pos = tuple(int(i) for i in np.argwhere(mine != run)[0])
            text += f"; first at {pos}: mine {mine[pos]}, run {run[pos]}"
        return self.line(label, nd == 0, text)


# ---------------------------------------------------------------------------
# aggregates
# ---------------------------------------------------------------------------


def aggregates(cnt, anyc, s1, s2, n_mvm: int):
    """Per time point: the rates, spreads, system-level alarm statistics and the
    frozen share of the protocol, from the per-array counts and the per-group
    sums of the signed statistic and of its square over the inferences."""
    n, T, K = cnt.shape
    g_all = s1 / n_mvm
    w_all = s2 / n_mvm - g_all * g_all  # population variance over the inferences
    out = []
    for ti in range(T):
        c = cnt[:, ti].astype(np.int64)
        gr = c.ravel() / n_mvm
        ar = c.sum(axis=1) / (n_mvm * K)
        an = anyc[:, ti].astype(np.int64) / n_mvm
        g50, g90, g99 = np.percentile(gr, [50, 90, 99])
        a50, a90 = np.percentile(ar, [50, 90])
        y50, y90 = np.percentile(an, [50, 90])
        p = int(c.sum()) / (n * n_mvm * K)
        g = g_all[:, ti]
        vg = float(np.var(g))
        # one-way random-effects split of the group means into arrays and groups
        s_g2 = float(np.var(g, axis=1, ddof=1).mean())
        s_a2 = float(np.var(g.mean(axis=1), ddof=1)) - s_g2 / K
        out.append({
            "fpr": p,
            "array_alarm": int(anyc[:, ti].astype(np.int64).sum()) / (n * n_mvm),
            "group_never": float(np.mean(c == 0)),
            "group_p50": float(g50), "group_p90": float(g90), "group_p99": float(g99),
            "group_max": float(gr.max()),
            "group_above_10": float(np.mean(gr > 0.10)),
            "group_above_50": float(np.mean(gr > 0.50)),
            "array_p50": float(a50), "array_p90": float(a90), "array_max": float(ar.max()),
            "array_any_p50": float(y50), "array_any_p90": float(y90),
            "array_any_max": float(an.max()), "array_any_above_50": float(np.mean(an > 0.50)),
            "array_alarm_indep": 1.0 - (1.0 - p) ** K, "array_alarm_union": K * p,
            "frozen_share": vg / (vg + float(w_all[:, ti].mean())),
            "frozen_array_part": s_a2 / (s_a2 + s_g2),
        })
    return out


def agg_check(rep, label: str, mine, rows):
    """Aggregates against a CSV file. frozen_array_part can sit near zero, so I
    take its differences on the unit scale of a share instead of its value."""
    pairs, scales = [], []
    for k in AGG_KEYS:
        run = np.array([float(r[k]) for r in rows])
        pairs.append(([m[k] for m in mine], run))
        scales.append(np.ones_like(run) if k == "frozen_array_part" else np.abs(run))
    return rep.rel(label, pairs, TOL_AGG, scales=scales)


def print_table(t_grid, agg):
    for lo in (0, len(AGG_KEYS) // 2):
        keys = AGG_KEYS[lo:lo + len(AGG_KEYS) // 2]
        print("    " + f"{'t/t0':>7}" + "".join(f"{SHORT[AGG_KEYS.index(k)]:>10}" for k in keys))
        for t, a in zip(t_grid, agg):
            print("    " + f"{t:>7g}" + "".join(f"{a[k]:>10.4g}" for k in keys))


# ---------------------------------------------------------------------------
# histograms, quantile, exceedances, bootstrap, jackknife, BCa
# ---------------------------------------------------------------------------


class CoverageError(ValueError):
    pass


def hist_quantile(H, le):
    """ln q of the (1 - FPR0) quantile of each merged histogram (rows of H):
    p = (1 - FPR0)(n - 1); i = first cell whose cumulative count reaches p + 1;
    ln q = ln e_{i-1} + f (ln e_i - ln e_{i-1})."""
    H = np.atleast_2d(np.asarray(H, dtype=np.float64))
    n = H.sum(axis=1)
    p1 = LEVEL * (n - 1.0) + 1.0
    cum = np.cumsum(H, axis=1)
    i = (cum < p1[:, None]).sum(axis=1)
    if i.min() < 1 or i.max() > N_EDGES - 1:
        raise CoverageError("quantile outside [1/4, 4]")
    rows = np.arange(H.shape[0])
    f = (p1 - cum[rows, i - 1]) / H[rows, i]
    return le[i - 1] + f * (le[i] - le[i - 1])


def exceed(lnq, Hw, above, w0: int, le):
    """Exceedances at q theta0 rho(t), q = exp(lnq) per row: for e_j < q <= e_{j+1}
    the cells j+2 ... 2049 plus cell j+1 times the log-linear share above q.
    Hw [M or 1, T, W]: cell counts of the stored window starting at cell w0;
    above [M or 1, T]: count of all cells above the window."""
    lnq = np.atleast_1d(np.asarray(lnq, dtype=float))
    M, W = len(lnq), Hw.shape[-1]
    jp1 = np.searchsorted(le, lnq, side="left")  # j + 1 = edges strictly below q
    idx = jp1 - w0
    if jp1.min() < 1 or jp1.max() > N_EDGES - 1 or idx.min() < 0 or idx.max() > W - 1:
        raise CoverageError(f"q in [{np.exp(lnq.min()):.4f}, {np.exp(lnq.max()):.4f}] "
                            f"outside the stored cells")
    S = np.cumsum(Hw[..., ::-1], axis=-1)[..., ::-1]
    S = np.concatenate([S, np.zeros(S.shape[:-1] + (1,))], axis=-1) + above[..., None]
    S = np.broadcast_to(S, (M,) + S.shape[1:])
    Hb = np.broadcast_to(Hw, (M,) + Hw.shape[1:])
    share = (le[jp1] - lnq) / (le[jp1] - le[jp1 - 1])
    rows = np.arange(M)
    return S[rows, :, idx + 1] + share[:, None] * Hb[rows, :, idx]


def bootstrap_weights(conf_index: int, n_cal: int, n_eval: int, B: int):
    """Replicate b draws n_cal calibration indices, then n_eval evaluation indices."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED_BASE, BR_BOOT, conf_index]))
    wc, we = np.empty((B, n_cal)), np.empty((B, n_eval))
    for b in range(B):
        wc[b] = np.bincount(rng.integers(0, n_cal, n_cal), minlength=n_cal)
        we[b] = np.bincount(rng.integers(0, n_eval, n_eval), minlength=n_eval)
    return wc, we


def bca(reps, est, jacks):
    """BCa bounds per time point. reps [B, T]; est [T]; jacks: list of [n_k, T]."""
    B = reps.shape[0]
    share = ((reps < est).sum(axis=0) + 0.5 * (reps == est).sum(axis=0)) / B
    share = np.clip(share, 1.0 / (2 * B), 1.0 - 1.0 / (2 * B))
    num = np.zeros(reps.shape[1])
    den = np.zeros(reps.shape[1])
    for J in jacks:
        nk = J.shape[0]
        U = (nk - 1) * (J.mean(axis=0) - J)
        num += (U ** 3).sum(axis=0) / nk ** 3
        den += (U ** 2).sum(axis=0) / nk ** 2
    lo, hi = np.empty(reps.shape[1]), np.empty(reps.shape[1])
    for ti in range(reps.shape[1]):
        z0 = PHI_INV(float(share[ti]))
        # all jackknife values equal: no acceleration
        a = num[ti] / (6.0 * den[ti] ** 1.5) if den[ti] > 0 else 0.0
        lv = [PHI(z0 + (z0 + z) / (1.0 - a * (z0 + z))) for z in Z_BOUNDS]
        lo[ti], hi[ti] = np.quantile(reps[:, ti], lv)
    return lo, hi


# ---------------------------------------------------------------------------
# arrays and statistic, rebuilt from the seeds
# ---------------------------------------------------------------------------


def build_array(conf, a: int, br_dev: int, br_in: int, cfg: E1Config, n_mvm: int):
    """Array a: the device generator draws W first, then the encoding; the input
    generator draws the N inputs. The readout is not part of the seed."""
    enc, sig, m, c, _ = conf
    si, mi, ci = SIGMA_GRID.index(sig), M_GRID.index(m), C_GRID.index(c)
    dev = np.random.default_rng(np.random.SeedSequence(
        [SEED_BASE, br_dev, a, ENC_ID[enc], si, mi, ci]))
    W = np.clip(dev.normal(0.0, cfg.w_sigma, (cfg.R, cfg.C)), -1.0, 1.0)
    state, layout = encodings.build(enc, W, m, sig, dev, cfg, lam_scale=c)
    xin = np.random.default_rng(np.random.SeedSequence([SEED_BASE, br_in, a]))
    return state, layout, xin.random((n_mvm, cfg.R))


def readout_u(state, layout, X, t: float, ratio: bool, cfg: E1Config) -> np.ndarray:
    """u [N, K]: OFF-side residual rounded to float32, times s(t) with the ratio readout."""
    M, _ = encodings.effective_matrix(state, layout, float(t), False, cfg)
    r = checksum.residuals(X @ M, layout).astype(np.float32).astype(np.float64)
    return encodings._ratio_scale(state, float(t), ratio) * r


_MODEL_CACHE: dict = {}


def model_band(conf, t_grid, p):
    """rho(t) = sd(t)/sd(t0) from model.r_moments; mu_hat is the model mean for
    encoding a and 0 for encoding b. The quadrature is slow, so I keep it."""
    key = (conf, tuple(t_grid))
    if key not in _MODEL_CACHE:
        enc, sig, m, c, ratio = conf
        _, sd0 = model.r_moments(enc, m, 0.0, sig, p, ratio, lam_scale=c)
        rho, mu_hat = [], []
        for t in t_grid:
            mu_t, sd_t = model.r_moments(enc, m, log(t), sig, p, ratio, lam_scale=c)
            rho.append(sd_t / sd0)
            mu_hat.append(mu_t if enc == "a" else 0.0)
        _MODEL_CACHE[key] = (np.array(rho), np.array(mu_hat))
    return _MODEL_CACHE[key]


def cells(values, thresholds):
    """Cell i holds the values with exactly i thresholds strictly below them."""
    return np.bincount(np.searchsorted(thresholds, values.ravel(), side="left"),
                       minlength=N_EDGES + 1)


def rebuild(conf, n_cal: int, n: int, n_eval: int, n_mvm: int, t_grid, window, cfg, p, le):
    """Calibration ensemble, theta0 and its histograms; first n evaluation arrays."""
    ratio = conf[4]
    K, T = cfg.C // conf[2], len(t_grid)
    e = np.exp(le)
    cal = np.empty((n_cal, n_mvm, K))
    for a in range(n_cal):
        state, layout, X = build_array(conf, a, BR_CAL_DEV, BR_CAL_IN, cfg, n_mvm)
        cal[a] = np.abs(readout_u(state, layout, X, 1.0, ratio, cfg))
    theta0 = float(np.quantile(cal, LEVEL, method="linear"))
    hcal = np.stack([cells(cal[a], theta0 * e) for a in range(n_cal)])
    del cal
    rho, mu_hat = model_band(conf, t_grid, p)
    f_band = theta0 * rho

    w0, w1 = int(window[0]), int(window[-1])
    out = dict(cnt=np.zeros((n, T, K), dtype=np.int64), anyc=np.zeros((n, T), dtype=np.int64),
               s1=np.zeros((n, T, K)), s2=np.zeros((n, T, K)),
               hist=np.zeros((n, T, w1 - w0 + 1), dtype=np.int64),
               hmax=np.zeros((n, T, w1 - w0 + 1), dtype=np.int64),
               above=np.zeros((n, T), dtype=np.int64), amax=np.zeros((n, T), dtype=np.int64))
    insample = np.empty((n, n_mvm, K)) if n == n_eval else None
    for a in range(n):
        state, layout, X = build_array(conf, a, BR_EVAL_DEV, BR_EVAL_IN, cfg, n_mvm)
        for ti, t in enumerate(t_grid):
            u = readout_u(state, layout, X, t, ratio, cfg)
            if ti == 0 and insample is not None:
                insample[a] = np.abs(u)  # the t0 calibration statistic, in sample
            d = u - mu_hat[ti]
            stat = np.abs(d)
            exc = stat > f_band[ti]
            out["cnt"][a, ti] = exc.sum(axis=0)
            out["anyc"][a, ti] = exc.any(axis=1).sum()
            out["s1"][a, ti] = d.sum(axis=0)
            out["s2"][a, ti] = (d * d).sum(axis=0)
            thr = f_band[ti] * e
            for key, akey, v in (("hist", "above", stat), ("hmax", "amax", stat.max(axis=1))):
                h = cells(v, thr)
                out[key][a, ti] = h[w0:w1 + 1]
                out[akey][a, ti] = h[w1 + 1:].sum()
    th_in = float(np.quantile(insample, LEVEL, method="linear")) if insample is not None else None
    return dict(out, theta0=theta0, hcal=hcal, rho=rho, f_band=f_band, theta0_in=th_in)


# ---------------------------------------------------------------------------
# run files
# ---------------------------------------------------------------------------


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def rows_of(rows, conf):
    enc, sig, m, c, ratio = conf
    return [r for r in rows
            if r["encoding"] == enc and float(r["sigma_nu"]) == sig and int(r["m"]) == m
            and int(r["c"]) == c and int(r["ratio_norm"]) == int(ratio)]


def counts_stems(run_dir: Path):
    """File stem of each configuration, read from partial/<stem>.json."""
    stems = {}
    for f in sorted((run_dir / "partial").glob("*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))["cal"]
        stems[(c["encoding"], float(c["sigma_nu"]), int(c["m"]), int(c["c"]),
               bool(c["ratio_norm"]))] = f.stem
    return stems


def check_setup(run_cfg: dict, cfg: E1Config, confs) -> list[str]:
    """Seeds, grids, FPR0, physics and configuration list as the protocol fixes them."""
    bad = []
    rc, e3 = run_cfg["config"], run_cfg["e3"]
    for key, want in (("branch_cal_device", BR_CAL_DEV), ("branch_cal_inputs", BR_CAL_IN),
                      ("branch_eval_device", BR_EVAL_DEV), ("branch_eval_inputs", BR_EVAL_IN),
                      ("branch_bootstrap", BR_BOOT), ("hist_lo", 0.25), ("hist_hi", 4.0),
                      ("hist_bins", N_EDGES - 1), ("ci_level", 0.95)):
        if rc.get(key) != want:
            bad.append(f"config.{key} = {rc.get(key)} (protocol {want})")
    if tuple(rc.get("main", ())) != MAIN:
        bad.append(f"config.main = {rc.get('main')} (protocol {list(MAIN)})")
    for key, want in (("seed_base", SEED_BASE), ("fpr0", FPR0), ("sigma_nu_grid", list(SIGMA_GRID)),
                      ("m_grid", list(M_GRID)), ("c_grid", list(C_GRID)),
                      ("fpr_gate", list(GATE)), ("fpr_gate_hi_sigma_on", list(GATE_HI_SIGMA_ON))):
        if e3.get(key) != want:
            bad.append(f"e3.{key} = {e3.get(key)} (protocol {want})")
    if json.loads(json.dumps(dataclasses.asdict(cfg))) != run_cfg["physics"]:
        bad.append("physics snapshot differs from E1Config")
    full = protocol_configurations()
    if run_cfg.get("cli_args", {}).get("smoke"):
        if any(c not in full for c in confs):
            bad.append("configuration outside the protocol's list")
    elif confs != full:
        bad.append("configuration list differs from the protocol's 41 in E3's order")
    return bad


# ---------------------------------------------------------------------------
# one configuration
# ---------------------------------------------------------------------------


def check_configuration(ci: int, conf, stem: str, ctx: dict) -> bool:
    run_dir, rc, cfg, p, le = ctx["run_dir"], ctx["rc"], ctx["cfg"], ctx["p"], ctx["le"]
    rep = Report(stem)
    tc = time.perf_counter()
    n_cal, N, B = int(rc["n_cal"]), int(rc["n_mvm"]), int(rc["n_boot"])
    n_eval = int(rc["n_eval_main"] if conf == MAIN else rc["n_eval"])
    K = cfg.C // conf[2]
    rows = rows_of(ctx["fpr_rows"], conf)
    cal_rows = rows_of(ctx["cal_rows"], conf)
    t_grid = [float(r["t_rel"]) for r in rows]
    T = len(t_grid)
    print(f"[{stem}] configuration {ci}; n_cal {n_cal}, n_eval {n_eval}, N {N}, K {K}, B {B}, "
          f"t/t0 = {', '.join(f'{t:g}' for t in t_grid)}")
    if not rows or len(cal_rows) != 1:
        rep.line("rows in fpr_scale.csv / calibration.csv", False, f"{len(rows)} / {len(cal_rows)}")
        print(f"[{stem}] FAIL\n")
        return False
    cal_row = cal_rows[0]
    try:
        z = dict(np.load(run_dir / "counts" / f"{stem}.npz"))
    except OSError as exc:
        rep.line("counts file", False, str(exc))
        print(f"[{stem}] FAIL\n")
        return False

    # ---- part 1: stored arrays ----------------------------------------------
    shapes = {"cnt": (n_eval, T, K), "anyc": (n_eval, T), "s1": (n_eval, T, K),
              "s2": (n_eval, T, K), "hcal": (n_cal, N_EDGES + 1), "log_edges": (N_EDGES,),
              "hist_above_window": (n_eval, T), "hmax_above_window": (n_eval, T),
              "q_star": (B,), "fpr_boot": (B, T), "alarm_boot": (B, T), "fpr_boot_eval": (B, T),
              "jk_cal_fpr": (n_cal, T), "jk_cal_alarm": (n_cal, T),
              "jk_eval_fpr": (n_eval, T), "jk_eval_alarm": (n_eval, T)}
    bad = [k for k, s in shapes.items() if k not in z or z[k].shape != s]
    win = z.get("window_cells", np.zeros(0, dtype=int))
    Wn = len(win)
    if Wn == 0 or not np.array_equal(win, np.arange(win[0], win[0] + Wn)) or win[-1] > N_EDGES:
        bad.append("window_cells")
    for k in ("hist_window", "hmax_window"):
        if k not in z or z[k].shape != (n_eval, T, Wn):
            bad.append(k)
    if int(z.get("n_mvm", -1)) != N or not np.array_equal(z.get("t_rel"), np.array(t_grid)):
        bad.append("n_mvm/t_rel")
    if not rep.line("file layout", not bad, ", ".join(bad) if bad else f"window cells {win[0]}..{win[-1]}"):
        print(f"[{stem}] FAIL\n")
        return False
    w0 = int(win[0])
    rep.rel("log edges against e_j of the protocol", [(le, z["log_edges"])], TOL_EDGE,
            scales=[np.ones(N_EDGES)])

    theta0 = float(z["theta0"])
    rho, _ = model_band(conf, t_grid, p)
    f_band = theta0 * rho
    rep.rel("theta0 npz / CSV files, rho, band", [
        (theta0, float(cal_row["theta0"])), ([theta0] * T, [float(r["theta0"]) for r in rows]),
        (rho, [float(r["rho"]) for r in rows]), (f_band, z["f_band"]),
        (f_band, [float(r["f_band"]) for r in rows])], TOL)
    rep.exact("n_cal, n_eval in the CSV files",
              np.array([[n_cal, n_eval]] * (T + 1)),
              np.array([[int(r["n_cal"]), int(r["n_eval"])] for r in rows + [cal_row]]))

    cnt, anyc = z["cnt"].astype(np.int64), z["anyc"].astype(np.int64)
    hist, hmax = z["hist_window"].astype(np.float64), z["hmax_window"].astype(np.float64)
    hab, mab = z["hist_above_window"].astype(np.float64), z["hmax_above_window"].astype(np.float64)
    hcal = z["hcal"].astype(np.float64)
    E = cnt.sum(axis=2)
    rep.exact("hcal: N K values per calibration array", hcal.sum(axis=1), np.full(n_cal, N * K))
    try:
        exc_band = exceed(np.zeros(n_eval), hist, hab, w0, le)
        max_band = exceed(np.zeros(n_eval), hmax, mab, w0, le)
        rep.exact("cells above the band = cnt over groups, anyc",
                  np.stack([exc_band, max_band]), np.stack([E, anyc]))
    except CoverageError as exc:
        rep.line("cells above the band = cnt over groups, anyc", False, str(exc))

    s1, s2 = z["s1"], z["s2"]
    agg_check(rep, "aggregates (stored counts, sums) vs fpr_scale",
              aggregates(cnt, anyc, s1, s2, N), rows)
    if conf == MAIN:
        first = ctx["first_rows"]
        n_first = int(rc["n_eval"])
        rep.exact("main_first_arrays: rows and n_eval", np.array([[t, n_first] for t in t_grid]),
                  np.array([[float(r["t_rel"]), int(r["n_eval"])] for r in first]))
        if len(first) == T:
            agg_check(rep, "main_first_arrays (stored counts, sums)", aggregates(
                cnt[:n_first], anyc[:n_first], s1[:n_first], s2[:n_first], N), first)

    # bootstrap, jackknife and intervals from the stored cells
    try:
        wc, we = bootstrap_weights(ci, n_cal, n_eval, B)
        lnq = hist_quantile(wc @ hcal, le)
        Hw = (we @ hist.reshape(n_eval, -1)).reshape(B, T, Wn)
        Mw = (we @ hmax.reshape(n_eval, -1)).reshape(B, T, Wn)
        fpr_boot = exceed(lnq, Hw, we @ hab, w0, le) / (n_eval * N * K)
        alarm_boot = exceed(lnq, Mw, we @ mab, w0, le) / (n_eval * N)
        fpr_boot_eval = (we @ E.astype(np.float64)) / (n_eval * N * K)
        rep.rel("replicates: q*, fpr, alarm, fpr eval-only", [
            (np.exp(lnq), z["q_star"]), (fpr_boot, z["fpr_boot"]),
            (alarm_boot, z["alarm_boot"]), (fpr_boot_eval, z["fpr_boot_eval"])], TOL)

        Htot, Mtot = hist.sum(axis=0)[None], hmax.sum(axis=0)[None]
        Atot, Mabt = hab.sum(axis=0)[None], mab.sum(axis=0)[None]
        lnq_jk = hist_quantile(hcal.sum(axis=0)[None, :] - hcal, le)
        jk_cal_fpr = exceed(lnq_jk, Htot, Atot, w0, le) / (n_eval * N * K)
        jk_cal_alarm = exceed(lnq_jk, Mtot, Mabt, w0, le) / (n_eval * N)
        jk_eval_fpr = (E.sum(axis=0) - E) / ((n_eval - 1) * N * K)
        jk_eval_alarm = (anyc.sum(axis=0) - anyc) / ((n_eval - 1) * N)
        rep.rel("jackknife: calibration and evaluation", [
            (jk_cal_fpr, z["jk_cal_fpr"]), (jk_cal_alarm, z["jk_cal_alarm"]),
            (jk_eval_fpr, z["jk_eval_fpr"]), (jk_eval_alarm, z["jk_eval_alarm"])], TOL)

        fpr = E.sum(axis=0) / (n_eval * N * K)
        alarm = anyc.sum(axis=0) / (n_eval * N)
        ci_lo, ci_hi = bca(fpr_boot, fpr, [jk_cal_fpr, jk_eval_fpr])
        pct_lo, pct_hi = np.percentile(fpr_boot, [2.5, 97.5], axis=0)
        ev_lo, ev_hi = bca(fpr_boot_eval, fpr, [jk_eval_fpr])
        al_lo, al_hi = bca(alarm_boot, alarm, [jk_cal_alarm, jk_eval_alarm])
        q_in = float(cal_row["theta0_eval_insample"]) / theta0
        fpr_in = exceed(np.log(q_in), Htot, Atot, w0, le)[0] / (n_eval * N * K)
        mine = dict(zip(INTERVAL_KEYS, (ci_lo, ci_hi, pct_lo, pct_hi, ev_lo, ev_hi,
                                        al_lo, al_hi, fpr_in)))
        rep.rel("intervals, fpr_insample vs fpr_scale",
                [(mine[k], [float(r[k]) for r in rows]) for k in INTERVAL_KEYS], TOL)
        gate = GATE_HI_SIGMA_ON if (conf[1] == 0.04 and conf[4]) else GATE
        rep.exact("within_e3_gate", ((fpr >= gate[0]) & (fpr <= gate[1])).astype(int),
                  np.array([int(r["within_e3_gate"]) for r in rows]))
        th_lo, th_hi = np.percentile(np.exp(lnq) * theta0, [2.5, 97.5])
        rep.rel("theta0 interval, q* range vs calibration.csv", [
            ([th_lo, th_hi, np.exp(lnq).min(), np.exp(lnq).max()],
             [float(cal_row[k]) for k in ("theta0_ci_lo", "theta0_ci_hi", "q_star_min",
                                          "q_star_max")])], TOL)
        exceed(np.log(np.array(WINDOW_MIN)), Htot, Atot, w0, le)  # coverage of [0.9, 1.1]
        ub = float(ci_hi.max())
        budget = f"largest BCa upper bound {100 * ub:.3f} % ({'within' if ub <= rc['fpr_budget_ucb'] else 'outside'} budget)"
    except CoverageError as exc:
        rep.line("stored cells cover every threshold used", False, str(exc))
        budget = ""

    # ---- part 2: rebuilt from the seeds ---------------------------------------
    if conf in R3_CONFS:
        n = min(ctx["n_check"] or n_eval, n_eval)
        tr = time.perf_counter()
        mine = rebuild(conf, n_cal, n, n_eval, N, t_grid, win, cfg, p, le)
        print(f"  rebuilt: {n_cal} calibration and {n} of {n_eval} evaluation arrays "
              f"({time.perf_counter() - tr:.0f} s)")
        rep.rel("rebuilt theta0", [(mine["theta0"], theta0)], TOL)
        rep.exact("rebuilt calibration histograms (hcal)", mine["hcal"], z["hcal"])
        rep.exact("rebuilt cnt", mine["cnt"], cnt[:n])
        rep.exact("rebuilt anyc", mine["anyc"], anyc[:n])
        rep.exact("rebuilt cells (statistic, largest)", np.stack([mine["hist"], mine["hmax"]]),
                  np.stack([z["hist_window"][:n], z["hmax_window"][:n]]))
        rep.exact("rebuilt counts above the window", np.stack([mine["above"], mine["amax"]]),
                  np.stack([z["hist_above_window"][:n], z["hmax_above_window"][:n]]))
        # the signed sums can cancel: I take their scale as sqrt(N s2) >= sum |d|
        scale = np.maximum(np.abs(z["s1"][:n]), np.sqrt(N * z["s2"][:n]))
        rep.rel("rebuilt s1 (to its scale sqrt(N s2)), s2",
                [(mine["s1"], z["s1"][:n]), (mine["s2"], z["s2"][:n])], TOL,
                scales=[scale, np.abs(z["s2"][:n])])
        my_agg = aggregates(mine["cnt"], mine["anyc"], mine["s1"], mine["s2"], N)
        print_table(t_grid, my_agg)
        if n == n_eval:
            rep.rel("rebuilt theta0 in sample vs calibration.csv",
                    [(mine["theta0_in"], float(cal_row["theta0_eval_insample"]))], TOL)
            agg_check(rep, "rebuilt aggregates vs fpr_scale", my_agg, rows)
        else:
            agg_check(rep, f"rebuilt aggregates vs stored counts ({n} arrays)", my_agg,
                      aggregates(cnt[:n], anyc[:n], s1[:n], s2[:n], N))
        if conf == MAIN and n >= int(rc["n_eval"]) and len(ctx["first_rows"]) == T:
            nf = int(rc["n_eval"])
            agg_check(rep, "rebuilt main_first_arrays", aggregates(
                mine["cnt"][:nf], mine["anyc"][:nf], mine["s1"][:nf], mine["s2"][:nf], N),
                ctx["first_rows"])

    if budget:
        print(f"  {budget}")
    verdict = "PASS" if not rep.fails else "FAIL (" + "; ".join(rep.fails) + ")"
    print(f"[{stem}] {verdict}  ({time.perf_counter() - tc:.0f} s)\n")
    return not rep.fails


# ---------------------------------------------------------------------------
# R5: two-stage intervals at t0
# ---------------------------------------------------------------------------

R5_RE = re.compile(
    r"coverage at t0 \(target exactly ([0-9.]+)\): (\d+) of (\d+) intervals above it "
    r"\(P\(X >= (\d+)\) = ([0-9.]+)\), (\d+) below it \(P = ([0-9.]+)\), "
    r"([0-9.]+) expected on each side")


def default_log(run_dir: Path, runstamp: str) -> Path:
    """logs/ beside results/ (or beside the output folder), as io_utils lays it out."""
    out_root = run_dir.resolve().parent
    root = out_root.parent.parent if out_root.parent.name.lower() == "results" else out_root.parent
    return root / "logs" / "E3.1" / f"E3.1_{runstamp}.log"


def binom_tail(n: int, k: int, p: float = 0.025) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    return sum(comb(n, j) * p ** j * (1.0 - p) ** (n - j) for j in range(k, n + 1))


def check_r5(fpr_rows, n_conf: int, log_path: Path, explicit: bool) -> bool:
    """At t0 the two-stage interval estimates exactly FPR0: I count the intervals
    that lie above it and below it, with the binomial tails at 2.5 % per side."""
    rep = Report("R5")
    t0 = [r for r in fpr_rows if float(r["t_rel"]) == 1.0]
    n = len(t0)
    above = sum(float(r["fpr_ci_lo"]) > FPR0 for r in t0)
    below = sum(float(r["fpr_ci_hi"]) < FPR0 for r in t0)
    pa, pb, expect = binom_tail(n, above), binom_tail(n, below), 0.025 * n
    print(f"[R5] coverage at t0 (target {FPR0:.3f}): {above} of {n} two-stage intervals above it "
          f"(P(X >= {above}) = {pa:.3f}), {below} below it (P(X >= {below}) = {pb:.3f}), "
          f"{expect:.1f} expected on each side")
    rep.exact("one t0 row per configuration", np.array(n), np.array(n_conf))
    if log_path.exists():
        print(f"  run log {log_path.name}")
        lines = [m for m in map(R5_RE.search, log_path.read_text(encoding="utf-8").splitlines()) if m]
        if not lines:
            rep.line("log: coverage line", False, "not found")
        else:
            g = lines[-1].groups()
            rep.exact("log: counts (n, above, k, below)",
                      np.array([n, above, above, below]),
                      np.array([int(g[2]), int(g[1]), int(g[3]), int(g[5])]))
            # the log prints the target and the tails to 3 decimals, the expectation to 1
            mine, logged = np.array([FPR0, pa, pb, expect]), np.array([float(g[i]) for i in (0, 4, 6, 7)])
            ok = bool(np.all(np.abs(mine - logged) <= np.array([5e-4, 5e-4, 5e-4, 5e-2]) + 1e-9))
            rep.line("log: target, tails, expectation", ok,
                     f"logged {', '.join(g[i] for i in (0, 4, 6, 7))}")
    elif explicit:
        rep.line("run log", False, f"{log_path} not found")
    else:
        print(f"  no run log at {log_path.name}; R5 printed only")
    print(f"[R5] {'PASS' if not rep.fails else 'FAIL'}\n")
    return not rep.fails


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="run directory, e.g. results/E3.1/<runstamp>")
    ap.add_argument("--n-eval-check", type=int, default=None,
                    help="evaluation arrays to rebuild per configuration (default: all)")
    ap.add_argument("--log", default=None,
                    help="run log for the R5 line (default: logs/E3.1/E3.1_<runstamp>.log of the run)")
    args = ap.parse_args()

    run_dir = Path(args.run)
    run_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg = E1Config()
    confs = [(e, float(s), int(m), int(c), bool(r)) for e, s, m, c, r in run_cfg["configurations"]]
    first_path = run_dir / "main_first_arrays.csv"
    ctx = {"run_dir": run_dir, "rc": run_cfg["config"], "cfg": cfg, "p": physics_params(cfg),
           "le": log_edges(), "n_check": args.n_eval_check,
           "fpr_rows": read_csv(run_dir / "fpr_scale.csv"),
           "cal_rows": read_csv(run_dir / "calibration.csv"),
           "first_rows": read_csv(first_path) if first_path.exists() else []}
    t_start = time.perf_counter()
    print(f"R3 independent check of {run_dir.name}: {len(confs)} configurations, "
          f"rebuilding {'all' if args.n_eval_check is None else args.n_eval_check} "
          f"evaluation arrays of the R3 ones\n")

    bad = check_setup(run_cfg, cfg, confs)
    for b in bad:
        print(f"  setup: {b}")
    print(f"[setup] {'PASS' if not bad else 'FAIL'}\n")
    ok_all = not bad

    stems = counts_stems(run_dir)
    for ci, conf in enumerate(confs):
        ok_all &= check_configuration(ci, conf, stems.get(conf, conf_name(conf)), ctx)
    missing = [conf_name(c) for c in R3_CONFS if c not in confs]
    if missing:
        print(f"not in this run, not rebuilt: {', '.join(missing)}\n")
    if len(missing) == len(R3_CONFS):
        ok_all = False

    runstamp = run_cfg.get("runstamp", run_dir.name)
    ok_all &= check_r5(ctx["fpr_rows"], len(confs),
                       Path(args.log) if args.log else default_log(run_dir, runstamp),
                       explicit=bool(args.log))

    print(f"R3 independent check: {'PASS' if ok_all else 'FAIL'}  "
          f"({time.perf_counter() - t_start:.0f} s)")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
