#!/usr/bin/env python3
"""E15.1: the rule of E15 with the spread of the statistic measured per group, for the whole array, or
as the average of the two, on arrays and images that neither E15 nor its trials used.

Run from the project root:

    python experiments/E15.1/E15_1_group_spread.py              (full run)
    python experiments/E15.1/E15_1_group_spread.py --smoke      (pipeline check, on development arrays)
    python experiments/E15.1/E15_1_group_spread.py --resume results/E15.1/<runstamp>

Outputs per run: results/E15.1/<runstamp>/{config.json, limits.csv, fpr.csv, detection.csv, nine.csv,
primary.csv, records/<set>_<b>.npz}, logs/E15.1/E15.1_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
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
import E14_1_probe_rules as e141  # noqa: E402
from E15_config import FAULTS, OFFSETS as ALL_OFFSETS, E15Config  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import MAIN, OFFSETS, READS, RULES, SETS, SPREADS, E151Config  # noqa: E402

EXP = "E15.1"
DATA = ROOT / "data" / "E14"
NAMES = [r[0] for r in RULES]
OI = [ALL_OFFSETS.index(o) for o in OFFSETS]


# ---------------------------------------------------------------------------
# arrays
# ---------------------------------------------------------------------------

class Array(e15m.Array):
    """E15's array that also keeps the mean square of every statistic per group at a renewal."""

    def statistics(self, X, c, s, k, g):
        u = super().statistics(X, c, s, k, g)
        self.last = (u ** 2).mean(axis=1)
        return u

    def renew(self, t, Xl, Xt, white):
        k = super().renew(t, Xl, Xt, white)                                   # its last statistics are those of the test inferences
        k["ms"] = self.last[OI].copy()
        return k


def spreads(ms):
    """Spread per group from the mean squares per group (offsets x K): spreads x offsets x K."""
    whole = np.broadcast_to(ms.mean(axis=1, keepdims=True), ms.shape)
    return np.sqrt(np.stack([whole, ms, 0.5 * (whole + ms)]))


def unused_blocks(specs, e14, e15, seed):
    """Up to four tiles per layer that neither E14 nor E15 used; E15's in the layers without any."""
    dev, held = net14.choose_blocks(specs, e14), e15m.other_blocks(specs, e14, e15.seed_base)
    used = {b[:3] for b in dev} | {b[:3] for b in held}
    out = []
    for li, n in enumerate(net14.detection_layers(specs, e14)):
        rows, cols = specs[n][4], specs[n][5]
        cb = min(e14.tile, cols)
        free = [(n, r * e14.tile, c * cb, cb) for r in range(rows // e14.tile) for c in range(cols // cb)
                if (n, r * e14.tile, c * cb) not in used]
        if not free:
            out += [tuple(b) for b in held if b[0] == n]
            continue
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2, li]))
        out += [free[i] for i in sorted(rng.choice(len(free), size=min(e14.blocks_per_layer, len(free)), replace=False))]
    return out, used


def prepare(e, e14, e15):
    """Blocks, weights and DAC codes of the inputs of the set fresh, as in E15."""
    _, network, _, _, draws = SETS[1]
    W, T, R = net14.load_inputs(network)
    specs = net14.layer_specs(W)
    M0 = {n: net14.as_matrix(W[sp[0]]) for n, sp in specs.items()}
    cal14, _, _ = net14.splits(e14, len(T["y"]))
    perm = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 1])).permutation(len(T["y"]))
    cal, ev = perm[e.first_image:e.first_image + e.n_images], perm[e.first_image + e.n_images:e.first_image + 2 * e.n_images]
    aq = net14.dac_scales(W, M0, specs, T, R, cal14, e14)
    blocks, used = unused_blocks(specs, e14, e15, e.seed_base)
    hw = net14.output_sizes(W, M0, specs, T, R, cal14)
    out = {}
    for k_, part, idx, plan in ((4, "Xl", cal, (e15.n_learn + e15.n_test, 1)), (7, "Xe", ev, e15.eval_runs)):
        pos = [e141.runs(np.random.SeedSequence([e.seed_base, k_, bi]), draws, plan, len(idx), *hw[b[0]]) for bi, b in enumerate(blocks)]
        for bi, x in enumerate(net14.block_inputs(W, M0, specs, T, R, idx, blocks, pos, aq, e14)):
            out[f"{part}{bi}"] = x.reshape(draws, plan[0] * plan[1], -1)
    for bi, (n_, r0, c0, cb) in enumerate(blocks):
        Wm = M0[n_].astype(np.float64)
        out[f"W{bi}"] = (Wm / net14.mapping_scale(Wm))[r0:r0 + 128, c0:c0 + cb]
    return out, {"blocks": blocks, "new_tiles": sum(b[:3] not in used for b in blocks)}


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def cal_job(bi, prep, e15, e14, e9):
    """Window statistics of the calibration inferences of a development block (reads x spreads x
    offsets x 2 x draws x windows x K)."""
    out = []
    for d in range(SETS[0][4]):
        X = {k_: prep[f"{k_}{bi}"][d] / 255.0 for k_ in ("Xl", "Xc")}
        Xl, Xt = X["Xl"][:e15.n_learn], X["Xl"][e15.n_learn:]
        A = Array(prep[f"W{bi}"].astype(np.float64), Xl, MODELS[e14.model], e15, e14, e9,
                  np.random.SeedSequence([e15.seed_base, 1, 0, bi, d]))
        one = []
        for ki, trt in enumerate(READS):
            A.rng = A.rngs[ki]
            k = A.renew(1.0, Xl, Xt, trt == "white")
            c, s, *_ = A.healthy(X["Xc"], A.read(1.0), trt == "white")
            u, q = A.statistics(X["Xc"], c, s, k, slice(None))[OI], spreads(k["ms"])
            one.append([[e15m.window_mr((u[oi] / q[si, oi]).astype(np.float32).astype(np.float64), e15.window) for oi in range(len(OFFSETS))]
                        for si in range(len(SPREADS))])
        out.append(one)
    return np.moveaxis(np.array(out), 0, 4)


def eval_job(bi, prep, lim, e, e15, e14, e9, draws):
    """Window decisions of the healthy groups and of the faulty group of every array of a block."""
    K, nw = prep[f"W{bi}"].shape[1] // e14.m, prep[f"Xe{bi}"].shape[1] // e15.window
    shape = (len(READS), len(RULES), len(e.t), draws, nw)
    rec = {"healthy": np.zeros(shape + (K,), np.float32), "faulty": np.zeros(shape + (len(FAULTS),), np.float32),
           "ms": np.zeros((len(READS), len(e.t), draws, len(OFFSETS), K)), "ms_use": np.zeros((len(READS), len(e.t), draws, len(OFFSETS), K))}
    for d in range(draws):
        X = {k_: prep[f"{k_}{bi}"][d] / 255.0 for k_ in ("Xl", "Xe")}
        Xl, Xt, Xe = X["Xl"][:e15.n_learn], X["Xl"][e15.n_learn:], X["Xe"]
        A = Array(prep[f"W{bi}"].astype(np.float64), Xl, MODELS[e14.model], e15, e14, e9, np.random.SeedSequence([e.seed_base, 1, bi, d]))
        fp = e15m.fault_plan(1, bi, d, A.R, A.K, A.m, e)
        for ki, trt in enumerate(READS):
            white, A.rng = trt == "white", A.rngs[ki]
            for ti, t in enumerate(e.t):
                k = A.renew(max(t / 2.0, 1.0), Xl, Xt, white)
                S = A.read(t)
                c, s, cd, ck, z = A.healthy(Xe, S, white)
                fc, fs, _ = A.faulty(Xe, S, white, z, cd, ck, fp)
                q = spreads(k["ms"])
                h = A.statistics(Xe, c, s, k, slice(None))[OI]
                rec["ms"][ki, ti, d], rec["ms_use"][ki, ti, d] = k["ms"], A.last[OI]
                f = A.statistics(Xe, fc, fs, k, slice(fp["g"], fp["g"] + 1))[OI]
                for ui, (_, o, sp) in enumerate(RULES):
                    oi, si = OFFSETS.index(o), SPREADS.index(sp)
                    L = lim[ki, si, oi]
                    for part, u, div in (("healthy", h, q[si, oi]), ("faulty", f, q[si, oi, fp["g"]])):
                        a, b = e15m.window_mr(u[oi] / div, e15.window)
                        rec[part][ki, ui, ti, d] = np.maximum(a / L[0], np.sqrt(b / L[1]))
    return rec


def worker(arg):
    kind, bi, e, e15, e14, run_dir, draws, prep = arg
    run_dir = Path(run_dir)
    out = run_dir / ("partial" if kind == "cal" else "records") / (f"cal_{bi}.npy" if kind == "cal" else f"fresh_{bi}.npz")
    if out.exists():
        return f"{kind}_{bi}", 0.0
    t0 = time.perf_counter()
    P = np.load(run_dir / "partial" / prep)
    tmp = out.with_name("tmp_" + out.name)
    if kind == "cal":
        np.save(tmp, cal_job(bi, P, e15, e14, E9Config()))
    else:
        np.savez_compressed(tmp, **eval_job(bi, P, np.load(run_dir / "records" / "limits.npz")["limits"], e, e15, e14, E9Config(), draws))
    tmp.rename(out)
    return f"{kind}_{bi}", time.perf_counter() - t0


def pooled_limits(run_dir, nb, alpha):
    """Limits of the two window statistics at half the window rate each (reads x spreads x offsets x 2)."""
    Z = [np.load(run_dir / "partial" / f"cal_{b}.npy") for b in range(nb)]
    out = np.zeros(Z[0].shape[:4])
    for i in np.ndindex(out.shape):
        out[i] = np.quantile(np.concatenate([z[i].ravel() for z in Z]), 1.0 - alpha / 2.0)
    return out


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables(run_dir, e, nb):
    Z = [dict(np.load(run_dir / "records" / f"fresh_{b}.npz")) for b in range(nb)]
    lim = np.load(run_dir / "records" / "limits.npz")["limits"]
    bt = e15m.Boot(nb, dataclasses.replace(E15Config(), seed_base=e.seed_base, n_boot=e.n_boot, level=e.level))
    n, k0 = 1001, 100
    rows_f, rows_d, rows_9, held, nine = [], [], [], {}, {}
    for ki, ui, ti in np.ndindex(len(READS), len(RULES), len(e.t)):
        base = {"read": READS[ki], "rule": NAMES[ui], "t_rel": e.t[ti]}
        key = (READS[ki], NAMES[ui], e.t[ti])
        H = e15m.hist([e15m.as_codes(z["healthy"][ki, ui, ti], "mr") for z in Z], n)
        HW = bt.W @ H
        held[key] = e15m.share(HW, np.full(len(HW), k0), np.zeros(len(HW)))
        k, g = e15m.exact(HW, e.alpha_window)
        a = bt.ci(held[key])
        per_group = np.concatenate([(e15m.as_codes(z["healthy"][ki, ui, ti], "mr") >= k0).mean(axis=1).ravel() for z in Z])
        rows_f.append({**base, "window_rate": a[0], "window_rate_lo": a[1], "window_rate_hi": a[2],
                       "window_rate_block_max": float((H[:, k0:].sum(axis=1) / H.sum(axis=1)).max()),
                       "groups_above_10_percent": float((per_group > 0.1).mean()), "k_matched": int(k[0]), "g_matched": float(g[0])})
        parts = []
        for fi, fault in enumerate(FAULTS):
            G = bt.W @ e15m.hist([e15m.as_codes(z["faulty"][ki, ui, ti][..., fi], "mr") for z in Z], n)
            pm, ph = e15m.share(G, k, g), e15m.share(G, np.full(len(G), k0), np.zeros(len(G)))
            if fault in e15m.HARM:
                parts.append((pm, ph))
            a, b = bt.ci(pm), bt.ci(ph)
            rows_d.append({**base, "fault": fault, "power": a[0], "power_lo": a[1], "power_hi": a[2],
                           "power_t0_limits": b[0], "power_t0_limits_lo": b[1], "power_t0_limits_hi": b[2]})
        nine[key] = [np.mean([p[i] for p in parts], axis=0) for i in (0, 1)]
        a, b = bt.ci(nine[key][0]), bt.ci(nine[key][1])
        rows_9.append({**base, "power": a[0], "power_lo": a[1], "power_hi": a[2], "power_t0_limits": b[0],
                       "power_t0_limits_lo": b[1], "power_t0_limits_hi": b[2]})
    tp = e.t_primary
    N = lambda r: nine[("state", r, tp)][0]  # noqa: E731
    at = f"t/t0 = {tp:g}"
    claims = [("P1", f"windows of healthy groups reported with the limits of t0, {MAIN} - 0.01, {at}", held[("state", MAIN, tp)] - 0.01),
              ("P2", f"detection, mean of nine faults, {MAIN} - p1_array (the spread), {at}", N(MAIN) - N("p1_array")),
              ("P3", f"detection, mean of nine faults, {MAIN} - none_shrunk (the probe), {at}", N(MAIN) - N("none_shrunk")),
              ("P4", f"detection, mean of nine faults, rows_shrunk - {MAIN}, {at}", N("rows_shrunk") - N(MAIN))]
    p = [bt.test(v) for _, _, v in claims]
    prim = []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        est, lo, hi = bt.ci(v)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": p_, "p_holm": ph})
    rows_l = [{"read": READS[ki], "offset": OFFSETS[oi], "spread": SPREADS[si], "running_sum": float(lim[ki, si, oi, 0]),
               "sum_of_squares": float(lim[ki, si, oi, 1])} for ki, si, oi in np.ndindex(lim.shape[:3])]
    for name, rows in (("limits", rows_l), ("fpr", rows_f), ("detection", rows_d), ("nine", rows_9), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_f, rows_9, prim


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E15.1")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e15, e14 = E151Config(), E15Config(), E14Config()
    draws = SETS[1][4]
    if args.smoke:                                                            # evaluated on the development arrays, not on the set fresh
        e = dataclasses.replace(e, seed_base=20261247, t=(1.0, 1e4), n_boot=200)
        e15 = dataclasses.replace(e15, seed_base=20261249, eval_runs=(2, 1000))
        e14, draws = dataclasses.replace(e14, blocks_per_layer=1), 2
    inputs = [ROOT / "experiments" / n for n in (
        "E15.1/E15_1_group_spread.py", "E15.1/E15_1_config.py", "E15.1/E15_1_protocol.md", "E15.1/independent/e151_check.py",
        "E15/E15_rule_design.py", "E15/E15_config.py", "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py", "E14/E14_workload.py",
        "E14/E14_config.py", "E11/E11_false_alarm_control.py", "E10/E10_detection_bound.py", "E9/E9_measured_statistics.py",
        "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = net14.file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    bad = [n for n, s in INPUT_SHA256.items()
           if not (DATA / n).exists() or hashlib.sha256((DATA / n).read_bytes()).hexdigest() != s]
    if (missing and not args.smoke) or bad:
        print("E15.1: inputs missing or changed: " + ", ".join(missing + bad), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e15_1": dataclasses.asdict(e), "e15": dataclasses.asdict(e15), "e14": dataclasses.asdict(e14), "rules": RULES,
                                  "main": MAIN, "reads": READS, "sets": SETS, "draws": draws, "smoke": args.smoke}))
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
        log.info("%s run %s starting (smoke=%s, %d rules, %d faults, %d ages)", EXP, runstamp, args.smoke, len(RULES), len(FAULTS), len(e.t))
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
        dev, dmeta = e15m.prepare(0, e15, e14)
        np.savez(run_dir / "partial" / "prep_dev.npz", **dev)
        meta = {"dev": dmeta["blocks"]}
        if args.smoke:
            meta.update(fresh=dmeta["blocks"], new_tiles=0)
        else:
            fresh, fmeta = prepare(e, e14, e15)
            np.savez(run_dir / "partial" / "prep_fresh.npz", **fresh)
            meta.update(fresh=fmeta["blocks"], new_tiles=fmeta["new_tiles"])
        pj.write_text(json.dumps(meta), encoding="utf-8")
        log.info("inputs ready: %d development blocks, %d blocks for the evaluation, %d of them on tiles not used before (%.0f s)",
                 len(meta["dev"]), len(meta["fresh"]), meta["new_tiles"], time.perf_counter() - t0)
    meta = json.loads(pj.read_text(encoding="utf-8"))
    nd, nb = len(meta["dev"]), len(meta["fresh"])
    fresh = "prep_dev.npz" if args.smoke else "prep_fresh.npz"

    def go(kind, m, prep):
        with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
            for i, (tag, sec) in enumerate(pool.imap_unordered(worker, [(kind, b, e, e15, e14, str(run_dir), draws, prep) for b in range(m)])):
                if (i + 1) % 10 == 0 or i + 1 == m:
                    log.info("job %s done (%.0f s); %d of %d, %.0f s since the start", tag, sec, i + 1, m, time.perf_counter() - t0)

    if not (run_dir / "records" / "limits.npz").exists():
        go("cal", nd, "prep_dev.npz")
        np.savez_compressed(run_dir / "records" / "limits.npz", limits=pooled_limits(run_dir, nd, e.alpha_window))
    go("ev", nb, fresh)
    rows_f, rows_9, prim = tables(run_dir, e, nb)
    again = eval_job(0, np.load(run_dir / "partial" / fresh), np.load(run_dir / "records" / "limits.npz")["limits"], e, e15, e14, E9Config(), draws)
    old = np.load(run_dir / "records" / "fresh_0.npz")
    log.info("R2: block 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r, q in zip(rows_f, rows_9):
        if r["read"] == "state" and r["t_rel"] == e.t_primary:
            log.info("%s: windows reported %.4f (%.4f to %.4f), largest block %.4f; nine faults, matched windows %.3f", r["rule"], r["window_rate"],
                     r["window_rate_lo"], r["window_rate_hi"], r["window_rate_block_max"], q["power"])
    for p_ in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p_["id"], p_["claim"], p_["estimate"], p_["lo"], p_["hi"], p_["p"], p_["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, runstamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
