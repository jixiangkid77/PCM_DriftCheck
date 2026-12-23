#!/usr/bin/env python3
"""E5.1: fault classes under the provisional statistics, at ensemble scale.

Part A repeats the fault-class table of E5 (encodings a and b; stuck at low
and high, soft deviations of 0.3 and 0.95, sign flip; sigma_nu = 0.02,
m = 16, c = 1, ratio readout) with E5's trial semantics on the 500-array
evaluation ensemble of E3.1, theta0 from the calibration ensemble of E3.1,
and array bootstrap intervals. Part B applies every fault class of E9.1
(cells, rows, bit lines, word lines, inputs, ADC) to the differential encoding
of the E3.1 arrays, with the engine of E9.1.

Run from the project root:

    python experiments/E5.1/E5_1_fault_classes.py              (full run)
    python experiments/E5.1/E5_1_fault_classes.py --smoke      (pipeline check)
    python experiments/E5.1/E5_1_fault_classes.py --resume results/E5.1/<runstamp>

Outputs per run: results/E5.1/<runstamp>/{config.json, table.csv, detection.csv,
keep.csv, dmin.csv, calibration.csv, fault_free.csv, audit.csv,
records/<configuration>.npz, partial/<configuration>.json}, logs/E5.1/E5.1_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

from pcm_drift import encodings, model  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_1_backtest_scale import array_stats, build_array, tag_of  # noqa: E402
from E3_validity_domain_scan import ENC_ID, physics_params  # noqa: E402
from E5_fault_class_coverage import class_dm  # noqa: E402
from E5_1_config import CONFIGS_PROV, E51Config  # noqa: E402
from E9_1_config import E91Config  # noqa: E402
from E9_1_fault_classes import ProvisionalArray, run, write_csv  # noqa: E402


@dataclass(frozen=True)
class Shape:
    """Array size and inferences of the provisional ensembles (E1Config, E31Config)."""
    R: int
    C: int
    n_mvm: int


def provisional_views(cfg, e3, e31, n_cal):
    p = physics_params(cfg)

    def make(conf):
        _, _, enc, sig, m, c = conf
        t_grid = list(e3.t_rel_grid)
        sig_law = {ro: np.array([model.r_moments(enc, m, float(np.log(t)), sig, p, ro == "ratio", lam_scale=c)[1]
                                 for t in t_grid]) for ro in ("ratio", "direct")}
        make_eval = lambda a: ProvisionalArray(conf, cfg, e3, e31, e31.branch_eval_device,  # noqa: E731
                                               e31.branch_eval_inputs, a, e31.n_mvm)
        make_cal = lambda a: ProvisionalArray(conf, cfg, e3, e31, e31.branch_cal_device,  # noqa: E731
                                              e31.branch_cal_inputs, a, e31.n_mvm)
        return t_grid, make_eval, make_cal, n_cal, sig_law, e3.fpr0
    return make


class E31Reference:
    """R0 against E3.1: theta0 and the band counts of the counts files (first arrays)."""

    def __init__(self, e31_run):
        self.run = ROOT / e31_run

    def _file(self, name, ro):
        conf = next(cf for cf in CONFIGS_PROV if cf[0] == name)
        _, _, enc, sig, m, c = conf
        return self.run / "counts" / f"{tag_of(enc, sig, m, c, ro == 'ratio')}.npz"

    def theta(self, name, theta0):
        f = self._file(name, "ratio")
        if not f.exists():
            return False, "E3.1 counts not found"
        th = float(np.load(f)["theta0"])
        return abs(th - theta0) <= 1e-12 * abs(th), f"E3.1 {th:.10g}"

    def counts(self, name, theta0, cnts):
        out, nd, found, missing = [], 0, 0, []
        for ro, cn in cnts.items():
            f = self._file(name, ro)
            if not f.exists():
                missing.append(ro)
                continue
            z = np.load(f)
            found += 1
            d = int((z["cnt"][: cn.shape[0]] != cn).sum())
            nd += d
            out.append(f"{ro}: band counts differing {d}")
        if missing:
            out.append("no E3.1 record for the " + " and ".join(missing) + " readout")
        status = "FAIL" if found == 0 or nd else "PASS"
        return {"configuration": name, "status": status, "detail": "; ".join(out)}


def part_a(run_dir, log, smoke, cfg, e3, e31, e51, n_eval, n_cal, n_mvm, n_boot):
    """The E5 table on the E3.1 ensembles, E5's trial semantics."""
    part = run_dir / "partial" / "table.json"
    if part.exists():
        log.info("part A: kept from an earlier segment")
        d = json.loads(part.read_text(encoding="utf-8"))
        write_csv(run_dir / "table.csv", d["rows"])
        return d["ok"]
    tc = time.perf_counter()
    p = physics_params(cfg)
    sig, m, c = e51.sigma_nu, e51.m, e51.c
    lam = c / m
    si, mi, ci = e3.sigma_nu_grid.index(sig), e3.m_grid.index(m), e3.c_grid.index(c)
    t_grid = list(e3.t_rel_grid)
    T = len(t_grid)
    rows, ok = [], True
    rec = {}
    a_ = (1.0 - e51.ci_level) / 2.0
    n_trials = e51.n_trials
    for enc in e51.encodings:
        mu_hat, rho = [], []
        _, sd0 = model.r_moments(enc, m, 0.0, sig, p, True, lam_scale=c)
        for t in t_grid:
            mu_t, sd_t = model.r_moments(enc, m, float(np.log(t)), sig, p, True, lam_scale=c)
            mu_hat.append(mu_t if enc == "a" else 0.0)
            rho.append(sd_t / sd0)
        cal0 = []
        for a in range(n_cal):
            st, ly, X = build_array(enc, sig, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs, cfg, e3, n_mvm)
            cal0.append(np.abs(array_stats(st, ly, X, t_grid[:1], cfg, True, mu_hat[:1])[0][0]).ravel())
        theta0 = float(np.quantile(np.concatenate(cal0), 1.0 - e3.fpr0))
        del cal0
        band = [theta0 * r_ for r_ in rho]
        frng = np.random.default_rng(np.random.SeedSequence(
            [e3.seed_base, e51.fault_seed_branch, ENC_ID[enc], si, mi, ci]))
        trials = []
        for kind, d in e51.classes:
            per_t = []
            for ti in range(T):
                per_t.append({"a": frng.integers(0, n_eval, n_trials), "i": frng.integers(0, cfg.R, n_trials),
                              "j": frng.integers(0, cfg.C, n_trials), "n": frng.integers(0, n_mvm, n_trials),
                              "br": frng.integers(0, 2, n_trials),
                              "sg": np.where(frng.integers(0, 2, n_trials) == 0, 1.0, -1.0)})
            trials.append(per_t)
        F = len(e51.classes)
        hits = np.zeros((F, T, n_eval), np.int64)
        ntr = np.zeros((F, T, n_eval), np.int64)
        cnt = np.zeros((n_eval, T, cfg.C // m), np.int64)
        for a in range(n_eval):
            st, ly, X = build_array(enc, sig, m, c, a, e31.branch_eval_device, e31.branch_eval_inputs, cfg, e3, n_mvm)
            stats = array_stats(st, ly, X, t_grid, cfg, True, mu_hat)
            for ti, t in enumerate(t_grid):
                u, v, av = stats[ti]
                cnt[a, ti] = (av > band[ti]).sum(axis=0)
                s_t = encodings._ratio_scale(st, float(t), True)
                r = u / s_t
                L = float(np.log(t))
                for fi, (kind, d) in enumerate(e51.classes):
                    tr = trials[fi][ti]
                    sel = tr["a"] == a
                    if not sel.any():
                        continue
                    i, j, n_in = tr["i"][sel], tr["j"][sel], tr["n"][sel]
                    k = j // ly.m
                    dm = class_dm(enc, kind, d, st, ly, cfg, p, i, j, tr["br"][sel], tr["sg"][sel], L)
                    r1 = r[n_in, k] - lam * X[n_in, i] * dm
                    hits[fi, ti, a] = int((np.abs(s_t * r1 - mu_hat[ti]) > band[ti]).sum())
                    ntr[fi, ti, a] = int(sel.sum())
            if (a + 1) % 100 == 0 or a + 1 == n_eval:
                log.info("part A, encoding %s: %d of %d arrays (%.1f s)", enc, a + 1, n_eval, time.perf_counter() - tc)
        # R0 against E3.1 (band counts and theta0)
        f = ROOT / "results/E3.1/20261220_0404/counts" / f"{tag_of(enc, sig, m, c, True)}.npz"
        if not smoke:
            if f.exists():
                z = np.load(f)
                nd = int((z["cnt"][:n_eval] != cnt).sum())
                dth = abs(float(z["theta0"]) - theta0) / theta0
                ok_r0 = nd == 0 and dth <= 1e-12
                ok &= ok_r0
                log.info("part A R0, encoding %s: theta0 rel. diff %.1e, band counts differing %d: %s", enc, dth, nd,
                         "PASS" if ok_r0 else "FAIL")
            else:
                ok = False
                log.info("part A R0, encoding %s: FAIL (E3.1 counts not found)", enc)
        brng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, e51.branch_bootstrap, ENC_ID[enc]]))
        w = np.stack([np.bincount(brng.integers(0, n_eval, n_eval), minlength=n_eval)
                      for _ in range(n_boot)]).astype(np.float64)
        rec[f"{enc}_hits"], rec[f"{enc}_trials"], rec[f"{enc}_cnt"] = hits, ntr, cnt
        rec[f"{enc}_theta0"], rec[f"{enc}_band"], rec[f"{enc}_mu_hat"] = theta0, np.asarray(band), np.asarray(mu_hat)
        dm_cache = {}
        for fi, (kind, d) in enumerate(e51.classes):
            for ti, t in enumerate(t_grid):
                L = float(np.log(t))
                h, n_ = hits[fi, ti], ntr[fi, ti]
                p1 = float(h.sum() / n_.sum())
                bs = (w @ h) / (w @ n_)
                key = (enc, kind, round(float(d), 6), round(L, 9))
                if key not in dm_cache:
                    dm_cache[key] = model.fault_dm_nodes(enc, kind, float(d), L, sig, p)
                dmv, dmw = dm_cache[key]
                p1m = model.predict_p1(enc, m, L, sig, p, True, band[ti], dmv, dmw, lam_scale=c,
                                       mu_hat=(mu_hat[ti] if enc == "a" else 0.0))
                n90 = (np.log(0.1) / np.log(1.0 - p1)) if 0.0 < p1 < 1.0 else float("inf")
                fpr = float(cnt[:, ti].sum() / (n_eval * n_mvm * (cfg.C // m)))
                rows.append({"encoding": enc, "fault": kind, "delta": d, "t_rel": t, "theta0": theta0,
                             "band": band[ti], "fpr": fpr, "p1": p1, "p1_lo": float(np.quantile(bs, a_)),
                             "p1_hi": float(np.quantile(bs, 1 - a_)), "p1_model": p1m, "n90": n90,
                             "n_trials": int(n_.sum())})
        log.info("part A, encoding %s done: theta0 %.6g (%.1f s)", enc, theta0, time.perf_counter() - tc)
    rec["t_rel"] = np.asarray(t_grid)
    rec["classes"] = np.array([f"{k_}_{d_:g}" for k_, d_ in e51.classes])
    tmp_npz = run_dir / "records" / "table.tmp.npz"
    np.savez_compressed(tmp_npz, **rec)
    tmp_npz.replace(run_dir / "records" / "table.npz")
    tmp = part.with_suffix(".tmp")
    tmp.write_text(json.dumps({"rows": rows, "ok": ok}), encoding="utf-8")
    tmp.replace(part)
    write_csv(run_dir / "table.csv", rows)
    for r in rows:
        if r["t_rel"] == 1.0:
            log.info("part A, t0, encoding %s, %s %g: p1 %.4f [%.4f, %.4f], model %.4f, N90 %.4g", r["encoding"],
                     r["fault"], r["delta"], r["p1"], r["p1_lo"], r["p1_hi"], r["p1_model"], r["n90"])
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E5.1")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    cfg, e3, e31, e51 = E1Config(), E3Config(), E31Config(), E51Config()
    e91 = dataclasses.replace(E91Config(), adc_bits=e51.adc_bits)
    n_cal = e31.n_cal
    configs = CONFIGS_PROV
    if args.smoke:
        e31 = dataclasses.replace(e31, n_mvm=300)
        e91 = dataclasses.replace(e91, n_eval=12, n_boot=200)
        e51 = dataclasses.replace(e51, n_eval=12, n_boot=200, n_trials=2000)
        n_cal = 20
        configs = CONFIGS_PROV[:1]
    shape = Shape(cfg.R, cfg.C, e31.n_mvm)
    plan = {"e51": json.loads(json.dumps(dataclasses.asdict(e51))), "n_cal": n_cal,
            "inputs": ["E5.1/E5_1_fault_classes.py", "E5.1/E5_1_config.py", "E5.1/E5_1_protocol.md",
                       "E5.1/independent/e51_check.py",
                       "E5/E5_fault_class_coverage.py",
                       "E5/E5_config.py"]}

    def extra(run_dir, log, smoke):
        return part_a(run_dir, log, smoke, cfg, e3, e31, e51, e51.n_eval, n_cal, e31.n_mvm, e51.n_boot)

    return run("E5.1", configs, provisional_views(cfg, e3, e31, n_cal), E31Reference("results/E3.1/20261220_0404"),
               args, shape, e91, plan, extra)


if __name__ == "__main__":
    sys.exit(main())
