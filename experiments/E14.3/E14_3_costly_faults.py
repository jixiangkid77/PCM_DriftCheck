#!/usr/bin/env python3
"""E14.3: how well the rule of E15.1 finds the single faults that cost accuracy, and what its reports
cost per image. The sites and losses are those of E14.1 (one fault in the network, nine faults at one
column of each of the 70 blocks); the arrays of these blocks are programmed anew, on images that
neither E14 nor E14.1 used.

Run from the project root:

    python experiments/E14.3/E14_3_costly_faults.py              (full run)
    python experiments/E14.3/E14_3_costly_faults.py --smoke      (pipeline check, a part of the blocks, other seeds)
    python experiments/E14.3/E14_3_costly_faults.py --resume results/E14.3/<runstamp>

Outputs per run: results/E14.3/<runstamp>/{config.json, sites.csv, coverage.csv, stages.csv, per_image.csv,
primary.csv, records/block_<b>.npz}, logs/E14.3/E14.3_<runstamp>.log.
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
import multiprocessing as mp  # noqa: E402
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
from pcm_drift.devices import MODELS  # noqa: E402
from E3_1_backtest_scale import LIB_MODULES  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E14_config import E14Config, INPUT_SHA256  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_1_config import SITE_FAULTS, E141Config  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E15_config import FAULTS, E15Config  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import OFFSETS as OFFSETS4, SPREADS, E151Config  # noqa: E402
import E15_1_group_spread as e151  # noqa: E402
from E14_3_config import LIMITS, MAIN, RULES, SITES, WEIGHTS, E143Config  # noqa: E402

EXP = "E14.3"
DATA = ROOT / "data" / "E14"
NAMES = [r[0] for r in RULES]
FI = [FAULTS.index(f) for f in SITE_FAULTS]


def read_limits():
    """E15.1's limits for a constant read state (spreads x offsets x 2)."""
    out = np.zeros((len(SPREADS), len(OFFSETS4), 2))
    with open(ROOT / LIMITS, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["read"] == "state":
                out[SPREADS.index(r["spread"]), OFFSETS4.index(r["offset"])] = float(r["running_sum"]), float(r["sum_of_squares"])
    return out


def prepare(ids, e151c, e, e14, e15):
    """Weights and DAC codes of the inputs of E14's blocks ids, on the images of E15.1; checks per image
    and products per inference of the network."""
    W, T, R = net14.load_inputs("hwa")
    specs = net14.layer_specs(W)
    M0 = {n: net14.as_matrix(W[sp[0]]) for n, sp in specs.items()}
    cal14, _, _ = net14.splits(e14, len(T["y"]))
    perm = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 1])).permutation(len(T["y"]))
    a, n = e151c.first_image, e151c.n_images
    cal, ev = perm[a:a + n], perm[a + n:a + 2 * n]
    aq = net14.dac_scales(W, M0, specs, T, R, cal14, e14)
    every = net14.choose_blocks(specs, e14)
    blocks = [every[i] for i in ids]
    hw = net14.output_sizes(W, M0, specs, T, R, cal14)
    out = {}
    for k_, part, idx, plan in ((4, "Xl", cal, (e15.n_learn + e15.n_test, 1)), (7, "Xe", ev, e15.eval_runs)):
        pos = [e141.runs(np.random.SeedSequence([e.seed_base, k_, bi]), e.draws, plan, len(idx), *hw[b[0]]) for bi, b in zip(ids, blocks)]
        for bi, x in zip(ids, net14.block_inputs(W, M0, specs, T, R, idx, blocks, pos, aq, e14)):
            out[f"{part}{bi}"] = x.reshape(e.draws, plan[0] * plan[1], -1)
    for bi, (n_, r0, c0, cb) in zip(ids, blocks):
        Wm = M0[n_].astype(np.float64)
        out[f"W{bi}"] = (Wm / net14.mapping_scale(Wm))[r0:r0 + 128, c0:c0 + cb]
    load = {}
    for n_, sp in specs.items():
        pos = int(hw[n_][0] * hw[n_][1]) if n_ in hw else 1
        load[n_] = {"checks": math.ceil(sp[4] / 128) * math.ceil(sp[5] / e14.m) * pos, "products": int(sp[4] * sp[5] * pos)}
    return out, {"ids": list(ids), "blocks": [list(b) for b in blocks], "load": load}


def block_job(bi, prep, lim, e, e141c, e14, e15, e9):
    """Window statistics over their limits of the healthy groups and of E14.1's faulty group (rules x ages
    x draws x windows x groups or faults)."""
    K, nw = prep[f"W{bi}"].shape[1] // e14.m, prep[f"Xe{bi}"].shape[1] // e15.window
    shape = (len(RULES), len(e.t), e.draws, nw)
    rec = {"healthy": np.zeros(shape + (K,), np.float32), "faulty": np.zeros(shape + (len(SITE_FAULTS),), np.float32),
           "changed": np.zeros((len(e.t), e.draws, len(SITE_FAULTS)))}
    for d in range(e.draws):
        X = {k_: prep[f"{k_}{bi}"][d] / 255.0 for k_ in ("Xl", "Xe")}
        Xl, Xt, Xe = X["Xl"][:e15.n_learn], X["Xl"][e15.n_learn:], X["Xe"]
        A = e151.Array(prep[f"W{bi}"].astype(np.float64), Xl, MODELS[e14.model], e15, e14, e9, np.random.SeedSequence([e.seed_base, 1, bi, d]))
        fp, q0 = e141.fault_plan(bi, 0, A.R, A.K, A.m, e141c), None            # the site of E14.1 in every draw
        g = fp["g"]
        for ti, t in enumerate(e.t):
            k = A.renew(max(t / 2.0, 1.0), Xl, Xt, False)
            q = {"renewal": e151.spreads(k["ms"])}
            q0 = q["renewal"] if q0 is None else q0
            q["t0"] = q0
            S = A.read(t)
            c, s, cd, ck, z = A.healthy(Xe, S, False)
            fc, fs, act = A.faulty(Xe, S, False, z, cd, ck, fp)
            rec["changed"][ti, d] = act[:, FI].mean(axis=0)
            h = A.statistics(Xe, c, s, k, slice(None))[e151.OI]
            f = A.statistics(Xe, fc[:, FI], fs[:, FI], k, slice(g, g + 1))[e151.OI]
            for ui, (_, o, sp, when) in enumerate(RULES):
                oi, si = OFFSETS4.index(o), SPREADS.index(sp)
                for part, u, div in (("healthy", h, q[when][si, oi]), ("faulty", f, q[when][si, oi, g])):
                    a, b = e15m.window_mr(u[oi] / div, e15.window)
                    rec[part][ui, ti, d] = np.maximum(a / lim[si, oi, 0], np.sqrt(b / lim[si, oi, 1]))
    return rec


def worker(arg):
    bi, e, e141c, e14, e15, run_dir = arg
    run_dir = Path(run_dir)
    out = run_dir / "records" / f"block_{bi}.npz"
    if out.exists():
        return bi, 0.0
    t0 = time.perf_counter()
    rec = block_job(bi, np.load(run_dir / "partial" / "prep.npz"), read_limits(), e, e141c, e14, e15, E9Config())
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return bi, time.perf_counter() - t0


def tables(run_dir, e, e15, meta):
    ids, blocks, nb = meta["ids"], meta["blocks"], len(meta["ids"])
    Z = [dict(np.load(run_dir / "records" / f"block_{b}.npz")) for b in ids]
    with open(ROOT / SITES, encoding="utf-8") as fh:
        loss = {(int(r["block"]), r["fault"]): float(r["loss"]) for r in csv.DictReader(fh)}
    L = np.array([[loss[(b, f)] for f in SITE_FAULTS] for b in ids])
    bt = e15m.Boot(nb, dataclasses.replace(e15, seed_base=e.seed_base, n_boot=e.n_boot, level=e.level))
    n, k0 = 1001, 100
    weight = {"loss": np.maximum(np.rint(L * e.site_images), 0.0), "harmful": (L > e.harm + 1e-12).astype(float), "equal": np.ones_like(L)}   # whole numbers
    stage = np.array([b[0].split(".")[0] for b in blocks])
    rows_s = [{"block": b, "layer": blocks[i][0], "fault": f, "loss": L[i, fi]} for i, b in enumerate(ids) for fi, f in enumerate(SITE_FAULTS)]
    rows_c, rows_g, rows_i, keep = [], [], [], {}
    total = {k_: sum(v[k_] for v in meta["load"].values()) for k_ in ("checks", "products")}
    for ui, ti in np.ndindex(len(RULES), len(e.t)):
        rule, t = NAMES[ui], e.t[ti]
        H = e15m.hist([e15m.as_codes(z["healthy"][ui, ti], "mr") for z in Z], n)
        k, g = e15m.exact(bt.W @ H, e.alpha_window)
        G = np.stack([e15m.hist([e15m.as_codes(z["faulty"][ui, ti][..., fi], "mr") for z in Z], n) for fi in range(len(SITE_FAULTS))], axis=1)
        nw = G[0, 0].sum()
        fixed = G[..., k0:].sum(axis=2)                                            # blocks x faults: windows reported, limits of t0
        tail = np.concatenate([np.cumsum(G[..., ::-1], axis=2)[..., ::-1], np.zeros(G.shape[:2] + (1,))], axis=2)
        for r, v in zip(rows_s, fixed.ravel()):
            r[f"{rule}_t{t:g}"] = v / nw
        for name in WEIGHTS:
            w = weight[name]
            den = np.maximum(bt.W @ w.sum(axis=1), 1e-12) * nw
            a = bt.ci((bt.W @ (w * fixed).sum(axis=1)) / den)
            by_k = np.einsum("bf,bfk->bk", w, tail)                                # detection of a block at every limit, weighted
            m = (np.einsum("rb,br->r", bt.W, by_k[:, k])
                 + g * np.einsum("rb,br->r", bt.W, by_k[:, np.maximum(k - 1, 0)] - by_k[:, k])) / den
            keep[(name, rule, t)] = m
            b = bt.ci(m)
            rows_c.append({"weights": name, "rule": rule, "t_rel": t, "cases": int((w > 0).sum()), "detected_t0_limits": a[0], "detected_t0_limits_lo": a[1],
                           "detected_t0_limits_hi": a[2], "detected": b[0], "detected_lo": b[1], "detected_hi": b[2]})
        rate = {}
        for st in dict.fromkeys(stage):
            sel = stage == st
            rate[st] = H[sel][:, k0:].sum() / H[sel].sum()
            rows_g.append({"stage": st, "rule": rule, "t_rel": t, "blocks": int(sel.sum()), "healthy_windows_reported": rate[st],
                           "detected": float(fixed[sel].mean() / nw)})
        per = sum(v["checks"] * rate.get(n_.split(".")[0], float(np.mean(list(rate.values())))) for n_, v in meta["load"].items()) / e15.window
        rows_i.append({"rule": rule, "t_rel": t, "group_checks_per_image": total["checks"], "windows_per_image": total["checks"] / e15.window,
                       "false_reports_per_image": per, "share_of_windows": per / (total["checks"] / e15.window),
                       "products_of_verification": per * e.n_verify * 2048, "share_of_the_products_of_the_network": per * e.n_verify * 2048 / total["products"]})
    tp = e.t_primary
    c_ = lambda r, t: keep[("loss", r, t)]  # noqa: E731
    claims = [("P1", f"detection weighted by the loss, {MAIN} - none_const, t/t0 = {tp:g}", c_(MAIN, tp) - c_("none_const", tp)),
              ("P2", f"detection weighted by the loss, {MAIN} - none_shrunk, t/t0 = {tp:g}", c_(MAIN, tp) - c_("none_shrunk", tp)),
              ("P3", f"detection weighted by the loss, rows_shrunk - {MAIN}, t/t0 = {tp:g}", c_("rows_shrunk", tp) - c_(MAIN, tp)),
              ("P4", f"detection weighted by the loss minus every case equally, {MAIN}, t/t0 = {tp:g}", c_(MAIN, tp) - keep[("equal", MAIN, tp)])]
    p = [bt.test(v) for _, _, v in claims]
    prim = []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        est, lo, hi = bt.ci(v)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": p_, "p_holm": ph})
    for name, rows in (("sites", rows_s), ("coverage", rows_c), ("stages", rows_g), ("per_image", rows_i), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_c, rows_g, rows_i, prim


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E14.3")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e151c, e15, e14, e141c, ids = E143Config(), E151Config(), E15Config(), E14Config(), E141Config(), range(70)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261245, draws=2, t=(1.0, 1e4), n_boot=200)
        e151c, e15, ids = dataclasses.replace(e151c, first_image=3000), dataclasses.replace(e15, eval_runs=(2, 1000)), range(1, 70, 4)
    inputs = [ROOT / "experiments" / n for n in (
        "E14.3/E14_3_costly_faults.py", "E14.3/E14_3_config.py", "E14.3/E14_3_protocol.md", "E14.3/independent/e143_check.py",
        "E15.1/E15_1_group_spread.py", "E15.1/E15_1_config.py", "E15/E15_rule_design.py", "E15/E15_config.py", "E14.1/E14_1_probe_rules.py",
        "E14.1/E14_1_config.py", "E14/E14_workload.py", "E14/E14_config.py", "E9/E9_measured_statistics.py", "E9/E9_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")] + [ROOT / LIMITS, ROOT / SITES]
    h0 = net14.file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    bad = [n for n, s in INPUT_SHA256.items()
           if not (DATA / n).exists() or hashlib.sha256((DATA / n).read_bytes()).hexdigest() != s]
    if (missing and not args.smoke) or bad:
        print("E14.3: inputs missing or changed: " + ", ".join(missing + bad), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_3": dataclasses.asdict(e), "e15_1": dataclasses.asdict(e151c), "e15": dataclasses.asdict(e15),
                                  "e14_1": dataclasses.asdict(e141c), "e14": dataclasses.asdict(e14), "rules": RULES, "main": MAIN, "faults": SITE_FAULTS,
                                  "weights": WEIGHTS, "limits": LIMITS, "sites": SITES, "ids": list(ids), "smoke": args.smoke}))
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        log = io_utils.get_logger(EXP, ROOT / "logs" / EXP / f"{EXP}_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            log.info("%s run %s: resume refused; plan or inputs differ from config.json", EXP, runstamp)
            return 1
        log.info("%s run %s resumed", EXP, runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp=EXP, suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger(EXP, paths.logs / f"{EXP}_{runstamp}.log")
        log.info("%s run %s starting (smoke=%s, %d rules, %d faults, %d ages)", EXP, runstamp, args.smoke, len(RULES), len(SITE_FAULTS), len(e.t))
        snap = io_utils.config_snapshot(e, vars(args), {"runstamp": runstamp, "plan": plan,
                                                        "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    pj = run_dir / "partial" / "prep.json"
    if not pj.exists():
        arrs, meta = prepare(ids, e151c, e, e14, e15)
        np.savez(run_dir / "partial" / "prep.npz", **arrs)
        pj.write_text(json.dumps(meta), encoding="utf-8")
        del arrs
        log.info("inputs ready: %d blocks (%.0f s)", len(meta["ids"]), time.perf_counter() - t0)
    meta = json.loads(pj.read_text(encoding="utf-8"))
    with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
        for i, (b, sec) in enumerate(pool.imap_unordered(worker, [(b, e, e141c, e14, e15, str(run_dir)) for b in meta["ids"]])):
            if (i + 1) % 10 == 0 or i + 1 == len(meta["ids"]):
                log.info("block %d done (%.0f s); %d of %d, %.0f s since the start", b, sec, i + 1, len(meta["ids"]), time.perf_counter() - t0)
    rows_c, rows_g, rows_i, prim = tables(run_dir, e, e15, meta)
    b0 = meta["ids"][0]
    again = block_job(b0, np.load(run_dir / "partial" / "prep.npz"), read_limits(), e, e141c, e14, e15, E9Config())
    old = np.load(run_dir / "records" / f"block_{b0}.npz")
    log.info("R2: the first block computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in rows_c:
        log.info("%s, t/t0 %g, %s (%d cases): detected %.3f (%.3f to %.3f), with the limits of t0 %.3f", r["rule"], r["t_rel"], r["weights"], r["cases"],
                 r["detected"], r["detected_lo"], r["detected_hi"], r["detected_t0_limits"])
    for r in rows_i:
        log.info("%s, t/t0 %g: %.1f false reports per image (%.2f %% of the windows), %.2f %% of the products of the network", r["rule"], r["t_rel"],
                 r["false_reports_per_image"], 100 * r["share_of_windows"], 100 * r["share_of_the_products_of_the_network"])
    for p_ in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p_["id"], p_["claim"], p_["estimate"], p_["lo"], p_["hi"], p_["p"], p_["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, runstamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
