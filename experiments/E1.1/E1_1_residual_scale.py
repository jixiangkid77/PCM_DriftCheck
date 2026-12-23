#!/usr/bin/env python3
"""E1.1: phase A of E1 on 500 arrays, with intervals over arrays.

E1 measured the fault-free residual statistics and the false-alarm rate of a
constant threshold on 20 arrays. I repeat phase A on 500 arrays with the same
code path and seed policy (arrays 0-19 are those of E1), and add array
bootstrap intervals for the rate (theta recalibrated on every replicate), the
mean and the spread of the residual. The residuals are not stored: per array I
keep the sums, the exceedances and the ratio scale, which are what E2 needs.

Run from the project root:

    python experiments/E1.1/E1_1_residual_scale.py                 (full run)
    python experiments/E1.1/E1_1_residual_scale.py --smoke         (pipeline check)
    python experiments/E1.1/E1_1_residual_scale.py --replicate-e1 results/E1/<runstamp>
        (regression: 20 arrays; must reproduce the phase A rows of that E1
         record's summary.csv value for value)
    python experiments/E1.1/E1_1_residual_scale.py --resume results/E1.1/<runstamp>

Outputs per run: results/E1.1/<runstamp>/{config.json, summary.csv,
thresholds.csv, slope_ranking.csv, per_array_<enc>.npz, partial/*.json},
logs/E1.1/E1.1_<runstamp>.log.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import checksum, encodings, io_utils, metrics  # noqa: E402
from pcm_drift.crossbar import matmul  # noqa: E402
from E1_config import E1Config, make_inputs, make_weights, rng_device, smoke_config  # noqa: E402
from E1_1_config import E11Config  # noqa: E402
from E1_naive_checksum_failure import SUMMARY_FIELDS, invariant_selftest, row  # noqa: E402
from E3_1_backtest_scale import (LIB_MODULES, above_from_hist, bca_interval,  # noqa: E402
                                 hist_counts, percentile_interval, quantile_from_hist)

ENC_ID = {"a": 0, "b": 1, "c": 2}
BOOT_FIELDS = ["rate_boot_lo", "rate_boot_hi", "mean_boot_lo", "mean_boot_hi",
               "sigma_boot_lo", "sigma_boot_hi", "rate_cond_boot_lo", "rate_cond_boot_hi",
               "rate_cond_boot_undef"]
SLOPE_FIELDS = ["encoding", "sigma_nu", "m", "ratio_norm", "slope", "intercept", "n_points",
                "sigma_r_last"]


def edges_of(e11):
    e = np.exp(np.linspace(np.log(e11.hist_lo), np.log(e11.hist_hi), e11.hist_bins + 1))
    e[e11.hist_bins // 2] = 1.0
    return e


def collect(cfg, enc, si, mi, backend):
    """Residuals of one (encoding, sigma_nu, m) exactly as E1 phase A collects them."""
    sig, m = cfg.sigma_nu_grid[si], cfg.m_grid[mi]
    t_grid = np.asarray(cfg.t_rel_grid, dtype=float)
    T, A, N, K = len(t_grid), cfg.n_arrays, cfg.n_mvm, cfg.C // m
    R_all = {nm: np.empty((T, A, N, K), dtype=np.float32) for nm in (0, 1)}
    FLIP = np.zeros((T, A, K, 2), dtype=bool) if enc == "c" else None
    PFLIP = np.zeros((T, A, 3), dtype=float) if enc == "c" else None
    S_RATIO = np.empty((T, A))
    for a_i in range(A):
        W = make_weights(cfg, a_i)
        X = make_inputs(cfg, a_i)
        st, lay = encodings.build(enc, W, m, sig, rng_device(cfg, a_i, enc, si, mi), cfg)
        for ti, t in enumerate(t_grid):
            S_RATIO[ti, a_i] = encodings._ratio_scale(st, float(t), True)
            for nm in (0, 1):
                M, info = encodings.effective_matrix(st, lay, float(t), bool(nm), cfg)
                Y = matmul(X, M, backend)
                R_all[nm][ti, a_i] = checksum.residuals(Y, lay).astype(np.float32)
                if enc == "c":
                    FLIP[ti, a_i, :, nm] = checksum.group_flip_flags(info["flips"], lay)
            if enc == "c":
                fm = encodings.sign_flip_matrices(st, lay, float(t), cfg)
                PFLIP[ti, a_i] = [fm["pcm_ref"].mean(), fm["fixed_th_raw"].mean(),
                                  fm["fixed_th_norm"].mean()]
    return t_grid, R_all, FLIP, PFLIP, S_RATIO


def summarize(cfg, e11, enc, si, mi, t_grid, R_all, FLIP, PFLIP, boot, log):
    """E1 phase A rows (same formulas) plus array bootstrap intervals and checks."""
    sig, m = cfg.sigma_nu_grid[si], cfg.m_grid[mi]
    A, N = R_all[0].shape[1], R_all[0].shape[2]
    T = len(t_grid)
    rows, slopes, thetas, per_array = [], [], {}, {}
    edges = edges_of(e11)
    log_e = np.log(edges)
    checks_ok = True
    for nm in (0, 1):
        theta = metrics.calibrate_threshold(np.abs(R_all[nm][0]), cfg.fpr0)
        thetas[nm] = theta
        sigma_r_series = []
        K = R_all[nm].shape[3]
        n_a = float(N * K)
        s1 = np.empty((T, A)); s2 = np.empty((T, A)); exc = np.empty((T, A), np.int64)
        kc = np.zeros((T, A), np.int64); nc = np.zeros((T, A), np.int64)
        if boot:
            hist = np.empty((T, A, len(edges) + 1), np.int32)
        for ti in range(T):
            r64 = R_all[nm][ti].astype(np.float64)  # (A, N, K)
            s1[ti] = r64.sum(axis=(1, 2))
            s2[ti] = (r64 * r64).sum(axis=(1, 2))
            exg = (np.abs(R_all[nm][ti]) > theta).sum(axis=1)  # (A, K), compared as E1 does
            exc[ti] = exg.sum(axis=1)
            if enc == "c":
                keep = ~FLIP[ti, :, :, nm]
                kc[ti] = (exg * keep).sum(axis=1)
                nc[ti] = keep.sum(axis=1) * N
            if boot:
                for a in range(A):
                    hist[ti, a] = hist_counts(np.abs(R_all[nm][ti, a]), theta * edges)
        if boot:
            # bootstrap: arrays resampled; theta recalibrated from the merged t0 histograms
            brng = np.random.default_rng(np.random.SeedSequence(
                [cfg.seed_base, e11.branch_bootstrap, ENC_ID[enc], si, mi, nm]))
            ctop = np.cumsum(hist[..., ::-1], axis=-1)[..., ::-1]
            B = e11.n_boot
            q_b = np.empty(B); rate_b = np.empty((B, T)); mean_b = np.empty((B, T))
            sd_b = np.empty((B, T)); cond_b = np.full((B, T), np.nan); slope_b = np.empty(B)
            for b in range(B):
                w = np.bincount(brng.integers(0, A, A), minlength=A).astype(np.float64)
                q = quantile_from_hist(w @ hist[0], log_e, 1.0 - cfg.fpr0)
                q_b[b] = q
                ex = above_from_hist(ctop, hist, log_e, q)  # (T, A)
                tot = w.sum() * n_a
                rate_b[b] = ex @ w / tot
                mu = s1 @ w / tot
                mean_b[b] = mu
                sd_b[b] = np.sqrt(np.maximum(s2 @ w / tot - mu * mu, 0.0))
                if enc == "c":
                    den = nc @ w
                    cond_b[b] = np.where(den > 0, (kc @ w) / np.maximum(den, 1), np.nan)
                slope_b[b] = metrics.late_slope(t_grid, list(sd_b[b]), cfg.slope_t_min)[0]
            # leave-one-array-out jackknife for the BCa acceleration
            h0 = hist[0].sum(axis=0)
            jk_rate = np.empty((A, T))
            for j in range(A):
                q = quantile_from_hist(h0 - hist[0, j], log_e, 1.0 - cfg.fpr0)
                ex = above_from_hist(ctop, hist, log_e, q)  # (T, A)
                jk_rate[j] = (ex.sum(axis=1) - ex[:, j]) / ((A - 1) * n_a)
            S1, S2 = s1.sum(axis=1), s2.sum(axis=1)
            jk_mean = ((S1[None, :] - s1.T) / ((A - 1) * n_a))
            jk_sd = np.sqrt(np.maximum((S2[None, :] - s2.T) / ((A - 1) * n_a) - jk_mean ** 2, 0.0))
            jk_slope = np.array([metrics.late_slope(t_grid, list(jk_sd[j]), cfg.slope_t_min)[0]
                                 for j in range(A)])
            # R2: the unweighted merged histogram returns theta inside the cells that hold
            # the two order statistics the exact quantile interpolates between
            q1 = quantile_from_hist(h0, log_e, 1.0 - cfg.fpr0)
            v0 = np.abs(R_all[nm][0]).ravel().astype(np.float64)
            kq = int(np.floor((1.0 - cfg.fpr0) * (v0.size - 1)))
            pv = np.partition(v0, [kq, min(kq + 1, v0.size - 1)])
            e_lo = edges[max(int(np.searchsorted(edges, pv[kq] / theta, side="left")) - 1, 0)]
            e_hi = edges[min(int(np.searchsorted(edges, pv[min(kq + 1, v0.size - 1)] / theta,
                                                 side="left")), len(edges) - 1)]
            checks_ok &= bool(e_lo <= q1 <= e_hi)
        for ti, t in enumerate(t_grid):
            r_t = R_all[nm][ti]
            k_exc, n_tot = metrics.exceed_counts(r_t, theta)
            rate, lo, hi = metrics.wilson_ci(k_exc, n_tot)
            qs = metrics.signed_quantiles(r_t, cfg.quantile_levels)
            sig_r = float(np.std(r_t, dtype=np.float64))
            mean_r = float(np.mean(r_t, dtype=np.float64))
            sigma_r_series.append(sig_r)
            # R2: the per-array record reproduces the pooled row
            mu_pa = s1[ti].sum() / (A * n_a)
            sd_pa = np.sqrt(max(s2[ti].sum() / (A * n_a) - mu_pa ** 2, 0.0))
            checks_ok &= bool(int(exc[ti].sum()) == k_exc
                              and abs(mu_pa - mean_r) <= 1e-12 * max(abs(mean_r), sig_r)
                              and abs(sd_pa - sig_r) <= 1e-12 * sig_r)
            extra = {}
            if enc == "c":
                keep = ~FLIP[ti, :, :, nm]
                r_cond = np.swapaxes(r_t, 1, 2)[keep]
                kc_t, nc_t = metrics.exceed_counts(r_cond, theta)
                checks_ok &= bool(kc_t == int(kc[ti].sum()) and nc_t == int(nc[ti].sum()))
                extra = {"p_flip_pcm_ref": float(PFLIP[ti, :, 0].mean()),
                         "p_flip_fixed_raw": float(PFLIP[ti, :, 1].mean()),
                         "p_flip_fixed_norm": float(PFLIP[ti, :, 2].mean()),
                         "n_cond": nc_t, "n_exceed_cond": kc_t,
                         "rate_cond": kc_t / nc_t if nc_t else ""}
            r = row(phase="A", encoding=enc, sigma_nu=sig, m=m, ratio_norm=nm, t_rel=t,
                    n=n_tot, n_exceed=k_exc, rate=rate, ci_lo=lo, ci_hi=hi,
                    mean_r=mean_r, sigma_r=sig_r,
                    q01=qs[0], q05=qs[1], q25=qs[2], q50=qs[3], q75=qs[4], q95=qs[5],
                    q99=qs[6], **extra)
            if boot:
                rl, rh = bca_interval(rate_b[:, ti], rate, [jk_rate[:, ti]], e11.ci_level)
                ml, mh = bca_interval(mean_b[:, ti], mean_r, [jk_mean[:, ti]], e11.ci_level)
                sl, sh = bca_interval(sd_b[:, ti], sig_r, [jk_sd[:, ti]], e11.ci_level)
                r.update({"rate_boot_lo": rl, "rate_boot_hi": rh, "mean_boot_lo": ml,
                          "mean_boot_hi": mh, "sigma_boot_lo": sl, "sigma_boot_hi": sh})
                if enc == "c":
                    # replicates without a kept group have no conditional rate; the interval
                    # is given only when every replicate has one
                    undef = int(np.count_nonzero(~np.isfinite(cond_b[:, ti])))
                    r["rate_cond_boot_undef"] = undef
                    if undef == 0:
                        cl, ch = percentile_interval(cond_b[:, ti], e11.ci_level)
                        r.update({"rate_cond_boot_lo": cl, "rate_cond_boot_hi": ch})
            rows.append(r)
        slope, intercept, npts = metrics.late_slope(t_grid, sigma_r_series, cfg.slope_t_min)
        srow = {"encoding": enc, "sigma_nu": sig, "m": m, "ratio_norm": nm, "slope": slope,
                "intercept": intercept, "n_points": npts, "sigma_r_last": sigma_r_series[-1]}
        rec = {"s1": s1, "s2": s2, "exceed": exc, "n_per_array": np.int64(n_a)}
        if enc == "c":
            rec.update({"exceed_cond": kc, "n_cond": nc})
        if boot:
            srow["slope_boot_lo"], srow["slope_boot_hi"] = bca_interval(
                slope_b, slope, [jk_slope], e11.ci_level)
            srow["theta_ci_lo"] = theta * percentile_interval(q_b, e11.ci_level)[0]
            srow["theta_ci_hi"] = theta * percentile_interval(q_b, e11.ci_level)[1]
            rec.update({"q_boot": q_b, "rate_boot": rate_b, "mean_boot": mean_b, "sigma_boot": sd_b,
                        "slope_boot": slope_b, "jk_rate": jk_rate, "jk_mean": jk_mean,
                        "jk_sigma": jk_sd, "jk_slope": jk_slope})
            if enc == "c":
                rec["rate_cond_boot"] = cond_b
        slopes.append(srow)
        per_array[nm] = rec
    return rows, slopes, thetas, per_array, checks_ok


def file_hashes(paths):
    return {Path(p).relative_to(ROOT).as_posix(): hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in paths}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E1.1")
    ap.add_argument("--replicate-e1", default=None, metavar="E1_RECORD")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    ap.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    args = ap.parse_args()

    e11 = E11Config()
    cfg = dataclasses.replace(E1Config(), n_arrays=e11.n_arrays)
    if args.replicate_e1:
        cfg = E1Config()  # E1 as it ran: 20 arrays
    if args.smoke:
        cfg = dataclasses.replace(smoke_config(E1Config()), n_arrays=8)
        e11 = dataclasses.replace(e11, n_boot=200)
    boot = not args.replicate_e1

    inputs = [ROOT / "experiments" / n for n in (
        "E1.1/E1_1_residual_scale.py", "E1.1/E1_1_config.py", "E1.1/E1_1_protocol.md", "E1/E1_config.py",
        "E1/E1_naive_checksum_failure.py", "E3.1/E3_1_backtest_scale.py",
        "E1.1/independent/e11_check.py")] + [
        ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES]
    h0 = file_hashes(inputs)
    plan = {"config": json.loads(json.dumps(dataclasses.asdict(cfg))),
            "e11": json.loads(json.dumps(dataclasses.asdict(e11))),
            "smoke": args.smoke, "replicate": bool(args.replicate_e1)}
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        root = run_dir.parent.parent.parent if run_dir.parent.parent.name.lower() == "results" \
            else run_dir.parent.parent
        log = io_utils.get_logger("E1.1", root / "logs" / "E1.1" / f"E1.1_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            log.info("E1.1 run %s: resume refused, plan or input files differ from config.json", runstamp)
            return 1
        log.info("E1.1 run %s resumed", runstamp)
    else:
        suffix = "_smoke" if args.smoke else ("_replicate" if args.replicate_e1 else "")
        paths = io_utils.resolve_paths(args.out, exp="E1.1", suffix=suffix)
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger("E1.1", paths.logs / f"E1.1_{runstamp}.log")
        log.info("E1.1 run %s starting (smoke=%s, replicate=%s, arrays=%d, inferences=%d)",
                 runstamp, args.smoke, bool(args.replicate_e1), cfg.n_arrays, cfg.n_mvm)
        snap = io_utils.config_snapshot(cfg, vars(args), {
            "runstamp": runstamp, "e11": dataclasses.asdict(e11), "plan": plan,
            "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
        for k in ("python", "numpy", "platform"):
            snap.pop(k, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t_start = time.perf_counter()

    invariant_selftest(cfg, log, args.backend)
    (run_dir / "partial").mkdir(exist_ok=True)

    all_rows, all_slopes, theta_rows, checks = [], [], [], []
    for enc in cfg.encodings:
        payload = {"t_rel_grid": np.asarray(cfg.t_rel_grid, dtype=float),
                   "sigma_nu_grid": np.asarray(cfg.sigma_nu_grid), "m_grid": np.asarray(cfg.m_grid)}
        for si, sig in enumerate(cfg.sigma_nu_grid):
            for mi, m in enumerate(cfg.m_grid):
                tag = f"{enc}_s{sig:g}_m{m}"
                part = run_dir / "partial" / f"{tag}.json"
                arr = run_dir / "partial" / f"{tag}.npz"
                if part.exists() and arr.exists():
                    log.info("phase A: enc=%s sigma_nu=%g m=%d kept from an earlier segment", enc, sig, m)
                else:
                    tc = time.perf_counter()
                    t_grid, R_all, FLIP, PFLIP, S_RATIO = collect(cfg, enc, si, mi, args.backend)
                    rows, slopes, thetas, per_array, ok_c = summarize(
                        cfg, e11, enc, si, mi, t_grid, R_all, FLIP, PFLIP, boot, log)
                    del R_all
                    extra = {"p_flip": PFLIP} if enc == "c" else {}
                    np.savez_compressed(arr, s_ratio=S_RATIO, **extra, **{
                        f"{k}_norm{nm}": v for nm, d in per_array.items() for k, v in d.items()})
                    tmp = part.with_suffix(".tmp")
                    tmp.write_text(json.dumps({"rows": rows, "slopes": slopes, "checks": ok_c,
                                               "thetas": {str(k): v for k, v in thetas.items()}}),
                                   encoding="utf-8")
                    tmp.replace(part)
                    log.info("phase A: enc=%s sigma_nu=%g m=%d done (theta off/on = %.4g / %.4g), "
                             "record checks %s, %.1f s", enc, sig, m, thetas[0], thetas[1],
                             "PASS" if ok_c else "FAIL", time.perf_counter() - tc)
                d = json.loads(part.read_text(encoding="utf-8"))
                all_rows += d["rows"]
                all_slopes += d["slopes"]
                checks.append(d["checks"])
                for nm, srow in zip((0, 1), d["slopes"]):
                    trow = {"encoding": enc, "sigma_nu": sig, "m": m, "ratio_norm": nm,
                            "theta": d["thetas"][str(nm)], "fpr0": cfg.fpr0}
                    if boot:
                        trow.update({"theta_ci_lo": srow["theta_ci_lo"], "theta_ci_hi": srow["theta_ci_hi"]})
                    theta_rows.append(trow)
                z = np.load(arr)
                for k in z.files:
                    payload[f"{k}_s{si}_m{m}"] = z[k]
        if not args.replicate_e1:
            np.savez_compressed(run_dir / f"per_array_{enc}.npz", **payload)

    fields = SUMMARY_FIELDS + (BOOT_FIELDS if boot else [])
    th_fields = ["encoding", "sigma_nu", "m", "ratio_norm", "theta", "fpr0"] + (
        ["theta_ci_lo", "theta_ci_hi"] if boot else [])
    sl_fields = SLOPE_FIELDS + (["slope_boot_lo", "slope_boot_hi"] if boot else [])
    for name, rows, flds in (("summary.csv", all_rows, fields), ("thresholds.csv", theta_rows, th_fields),
                             ("slope_ranking.csv", all_slopes, sl_fields)):
        with open(run_dir / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=flds, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    log.info("written: summary.csv (%d rows), thresholds.csv (%d), slope_ranking.csv (%d)",
             len(all_rows), len(theta_rows), len(all_slopes))

    ok = True
    if args.replicate_e1:
        ref_dir = Path(args.replicate_e1)
        mism, n_cmp = 0, 0

        def cmp(mine, ref, keys):
            nonlocal mism, n_cmp
            for r, q in zip(mine, ref):
                for k in keys:
                    a, b = r.get(k, ""), q[k]
                    n_cmp += 1
                    if isinstance(a, str) or b == "":
                        mism += str(a) != b
                    else:
                        mism += float(a) != float(b)
        with open(ref_dir / "summary.csv", encoding="utf-8") as fh:
            ref_s = [r for r in csv.DictReader(fh) if r["phase"] == "A"]
        with open(ref_dir / "thresholds.csv", encoding="utf-8") as fh:
            ref_t = list(csv.DictReader(fh))
        with open(ref_dir / "c2_slope_ranking.csv", encoding="utf-8") as fh:
            ref_l = list(csv.DictReader(fh))
        cmp(all_rows, ref_s, SUMMARY_FIELDS)
        cmp(theta_rows, ref_t, ["encoding", "sigma_nu", "m", "ratio_norm", "theta", "fpr0"])
        cmp(all_slopes, ref_l, SLOPE_FIELDS)
        ok = (len(all_rows), len(theta_rows), len(all_slopes)) == (len(ref_s), len(ref_t), len(ref_l)) \
            and mism == 0
        log.info("R0 replicate E1 phase A (summary, thresholds, slope ranking): %d + %d + %d rows, "
                 "%d values compared, %d differ: %s", len(all_rows), len(theta_rows), len(all_slopes),
                 n_cmp, mism, "PASS" if ok else "FAIL")
    ok_r2 = all(checks)
    log.info("R2 per-array record reproduces every pooled row, and the unweighted histogram "
             "quantile lies in the cells of the two order statistics around theta: %s", "PASS" if ok_r2 else "FAIL")
    h1 = file_hashes(inputs)
    ok_in = h1 == h0
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E1.1 run %s complete in %.1f s; every number above traces to %s",
             runstamp, time.perf_counter() - t_start, run_dir)
    return 0 if (ok and ok_r2 and ok_in) else 1


if __name__ == "__main__":
    sys.exit(main())
