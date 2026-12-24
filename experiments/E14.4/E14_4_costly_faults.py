#!/usr/bin/env python3
"""E14.4: detection of the faults that cost accuracy with the check of E17 in the running network, with one pair of
limits and with limits per stage.

Run from the project root:

    python experiments/E14.4/E14_4_costly_faults.py              (full run)
    python experiments/E14.4/E14_4_costly_faults.py --smoke      (pipeline check, a part of the tiles, other seeds)
    python experiments/E14.4/E14_4_costly_faults.py --resume results/E14.4/<runstamp>

Outputs per run: results/E14.4/<runstamp>/{config.json, coverage.csv, sites.csv, primary.csv, records/*.npz},
logs/E14.4/E14.4_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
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
from E14_config import E14Config  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_1_config import E141Config  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E15_config import E15Config  # noqa: E402
from E17_config import ARMS, MAIN_ARM, RULES as RULES17, STAGES, E17Config  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E14_4_config import E17_RUN, FAULTS, LIMITS, MAIN, RULES, SITES, WEIGHTS, E144Config  # noqa: E402

EXP = "E14.4"
CORR = {a[0]: a[2] for a in ARMS}[MAIN_ARM]
UI = [[r[0] for r in RULES17].index(r) for r in RULES]
_D = None


def plan17(run17):
    """Configurations of a run of E17."""
    c = json.loads((run17 / "config.json").read_text(encoding="utf-8"))["plan"]
    e = E17Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in c["e17"].items()})
    e15 = dataclasses.replace(E15Config(), eval_runs=tuple(c["e15"]["eval_runs"]))
    return e, e15, dataclasses.replace(E14Config(), blocks_per_layer=c["e14"]["blocks_per_layer"])


def limits17(run17, rules, how):
    """(rule, stage) -> limits of the two window sums, arm timed."""
    out = {}
    with open(run17 / "limits.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["arm"] == MAIN_ARM and r["rule"] in rules and r["limits"] == how:
                for s in STAGES if r["stage"] == "all" else (r["stage"],):
                    out[r["rule"], s] = np.array([float(r["running_sum"]), float(r["sum_of_squares"])])
    return out


def chip_inputs(c, blocks, e, e17c, e15):
    """Inputs of the tiles from chip c of E17 at every renewal and in use."""
    D = _D
    store, use = D.images["use"]
    ps = e17.positions(D, blocks, (e.seed_base, 4, c), (e15.n_learn + e15.n_test, 1), len(store))
    pu = e17.positions(D, blocks, (e.seed_base, 7, c), e15.eval_runs, len(use))
    chip, out = e17.Chip(D, MODELS[D.e14.model], (e17c.seed_base, 9, 1, c)), {}
    for t in e.t:
        ti = e17c.t.index(t)
        chip.at(max(t / 2.0, 1.0), 1 + 2 * ti)
        gain = chip.gains("probe")
        X, _ = e17.run_images(D, store, blocks, ps, chip, gain)
        out.update({f"store_{t:g}_{i}": x for i, x in enumerate(X)})
        chip.at(t, 2 + 2 * ti)
        X, _ = e17.run_images(D, use, blocks, pu, chip, gain)
        out.update({f"use_{t:g}_{i}": x for i, x in enumerate(X)})
    return out


def tile_job(i, ids, blocks, e, e15, e14, run_dir):
    b, bi = blocks[i], ids[i]
    Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    Xd = np.load(run_dir / "partial" / "design.npz")[f"x{i}"] / 255.0
    K, w, nw = Wb.shape[1] // e14.m, e15.window, e15.eval_runs[0] * e15.eval_runs[1] // e15.window
    H = np.zeros((len(RULES), len(e.t), e.chips, nw, K, 2), np.float32)
    F = np.zeros((len(RULES), len(e.t), e.chips, nw, len(FAULTS), 2), np.float32)
    for c in range(e.chips):
        P = np.load(run_dir / "partial" / f"chip_{c}.npz")
        A = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e.seed_base, 1, bi, c]))
        fp, k0 = e141.fault_plan(bi, 0, A.R, A.K, A.m, E141Config()), None     # E14.1's site on every chip
        fp["j2"] = fp["j1"]                                                   # no second column here
        for ti, t in enumerate(e.t):
            A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, bi, c, ti]))
            Xs, X = P[f"store_{t:g}_{i}"] / 255.0, P[f"use_{t:g}_{i}"] / 255.0
            k = e17.renewal(A, max(t / 2.0, 1.0), Xs[:e15.n_learn], Xs[e15.n_learn:], CORR)
            k0 = k0 or k
            q, S = e17.spreads(k, k0), A.read(t)
            st, cd, ck = e17.healthy_stats(A, X, S, k, q, w)
            H[:, ti, c] = st[UI][..., :2]
            for fi, f in enumerate(FAULTS):
                X_, cs, s = A.group(X, S, f, fp, cd, ck, None)
                u = A.statistics(X_, cs, s, k, slice(fp["g"], fp["g"] + 1))
                for r, ui in enumerate(UI):
                    F[r, ti, c, :, fi] = e17.three(u[e17.OI[ui]] / q[ui, fp["g"]], w)[:, 0, :2]
    return {"healthy": H, "faulty": F}


def worker(arg):
    kind, i, ids, blocks, e, e17c, e15, e14, run_dir = arg
    out = Path(run_dir) / ("partial" if kind == "chip" else "records") / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = chip_inputs(i, blocks, e, e17c, e15) if kind == "chip" else tile_job(i, ids, blocks, e, e15, e14, Path(run_dir))
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


def tables(run_dir, run17, e, ids, blocks):
    R = [dict(np.load(run_dir / "records" / f"tile_{i}.npz")) for i in range(len(blocks))]
    stage = np.array([b[0].split(".")[0] for b in blocks])
    with open(ROOT / SITES, encoding="utf-8") as fh:
        loss = {(int(r["block"]), r["fault"]): float(r["loss"]) for r in csv.DictReader(fh)}
    L = np.array([[loss[b, f] for f in FAULTS] for b in ids])
    images = np.maximum(np.rint(L * e.site_images), 0.0)
    weight = {"loss": images, "harmful": (images > e.harm * e.site_images + 1e-9).astype(float), "equal": np.ones_like(L)}
    W = e17.resamples(stage, e.n_boot, [e.seed_base, 11, 0])
    rows_c, rows_s, V = [], [{"block": b, "layer": blocks[i][0], "fault": f, "loss": L[i, fi]} for i, b in enumerate(ids) for fi, f in enumerate(FAULTS)], {}
    for r, how, ti in np.ndindex(len(RULES), len(LIMITS), len(e.t)):
        lim = limits17(run17, RULES, LIMITS[how])
        hit = lambda x, i: ((x[..., 0] > lim[RULES[r], stage[i]][0]) | (x[..., 1] > lim[RULES[r], stage[i]][1]))  # noqa: E731,B023
        G = np.stack([hit(z["faulty"][r, ti], i).mean(axis=(0, 1)) for i, z in enumerate(R)])
        h = np.array([hit(z["healthy"][r, ti], i).mean() for i, z in enumerate(R)])
        for a, v in zip(rows_s, G.ravel()):
            a[f"{RULES[r]}_{LIMITS[how]}_t{e.t[ti]:g}"] = v
        for name in WEIGHTS:
            w = weight[name]
            v = (W @ (w * G).sum(axis=1)) / np.maximum(W @ w.sum(axis=1), 1e-12)
            V[name, r, how, ti] = v
            est, lo, hi = e17.interval(v, e.level)
            rows_c.append({"weights": name, "rule": RULES[r], "limits": LIMITS[how], "t_rel": e.t[ti], "cases": int((w > 0).sum()), "detected": est, "lo": lo, "hi": hi,
                           "healthy_windows_first_stage": float(h[stage == STAGES[0]].mean()), "healthy_windows_last_stage": float(h[stage == STAGES[-1]].mean())})
    tp, m, c, dg, st, po = e.t.index(e.t_primary), RULES.index(MAIN), RULES.index("none_const"), RULES.index("dig_p1_shrunk"), LIMITS.index("stage"), LIMITS.index("pool")
    at = f"t/t0 = {e.t_primary:g}"
    claims = [("P1", f"detection weighted by the loss, limits per stage, {MAIN} - none_const, {at}", V["loss", m, st, tp] - V["loss", c, st, tp]),
              ("P2", f"detection weighted by the loss, {MAIN}, limits per stage - one pair, {at}", V["loss", m, st, tp] - V["loss", m, po, tp]),
              ("P3", f"detection weighted by the loss, limits per stage, dig_p1_shrunk - {MAIN}, {at}", V["loss", dg, st, tp] - V["loss", m, st, tp])]
    p, prim = [e17.p_value(v) for _, _, v in claims], []
    for (pid, what, v), a, b in zip(claims, p, net14.holm(p)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("coverage", rows_c), ("sites", rows_s), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_c, prim


def start(exp, args, plan, h0, e, log_line):
    """Run directory and log of a new or resumed run; None if a resumed run has other inputs."""
    if args.resume:
        run_dir = Path(args.resume).resolve()
        log = io_utils.get_logger(exp, ROOT / "logs" / exp / f"{exp}_{run_dir.name}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            log.info("%s run %s: resume refused; plan or inputs differ from config.json", exp, run_dir.name)
            return None, log
        log.info("%s run %s resumed", exp, run_dir.name)
        return run_dir, log
    paths = io_utils.resolve_paths(args.out, exp=exp, suffix="_smoke" if args.smoke else "")
    log = io_utils.get_logger(exp, paths.logs / f"{exp}_{paths.runstamp}.log")
    log.info("%s run %s starting (smoke=%s, %s)", exp, paths.runstamp, args.smoke, log_line)
    snap = io_utils.config_snapshot(e, {k: v for k, v in vars(args).items() if k != "e17"}, {"runstamp": paths.runstamp, "plan": plan,
                                                                                           "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
    for k_ in ("python", "numpy", "platform"):
        snap.pop(k_, None)
    io_utils.save_json(snap, paths.run_dir / "config.json")
    return paths.run_dir, log


def pooled(jobs, e, log, t0, fn):
    with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
        for i, (tag, sec) in enumerate(pool.imap_unordered(fn, jobs)):
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                log.info("job %s done (%.0f s); %d of %d, %.0f s since the start", tag, sec, i + 1, len(jobs), time.perf_counter() - t0)


def base_inputs(own):
    return [ROOT / "experiments" / n for n in own + (
        "E17/E17_running_network.py", "E17/E17_config.py", "E14.2/E14_2_faults.py", "E14.2/E14_2_config.py", "E15.1/E15_1_group_spread.py",
        "E15.1/E15_1_config.py", "E15/E15_rule_design.py", "E15/E15_config.py", "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py",
        "E14/E14_workload.py", "E14/E14_config.py")] + [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17")
    ap.add_argument("--out", default="results/E14.4")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17 = E144Config(), (ROOT / args.e17).resolve()
    e17c, e15, e14_17 = plan17(run17)
    e14 = E14Config()
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261249, t=(1.0, 1e4), chips=min(2, e17c.chips), n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E14.4/E14_4_protocol.md", "E14.4/independent/e144_check.py")) +
                           [run17 / "limits.csv", ROOT / SITES])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E14.4: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_4": dataclasses.asdict(e), "e17_run": run17.name, "rules": RULES, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(RULES)} rules, {len(FAULTS)} faults, {len(e.t)} ages, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    _D = D = e17.Design(e17c, e14_17, e15)
    every = net14.choose_blocks(D.specs, e14)
    ids = list(range(0, len(every), 7)) if args.smoke else list(range(len(every)))
    blocks = [every[i] for i in ids]
    if not (run_dir / "partial" / "design.npz").exists():
        X, _ = e17.run_images(D, D.cal[:e17c.n_store], blocks, e17.positions(D, blocks, (e.seed_base, 6), (e15.n_learn, 1), e17c.n_store), None, None)
        np.savez_compressed(run_dir / "partial" / "design.npz", **{f"x{i}": x for i, x in enumerate(X)})
        io_utils.save_json({"ids": ids, "blocks": blocks}, run_dir / "partial" / "blocks.json")
    pooled([("chip", c, ids, blocks, e, e17c, e15, e14, str(run_dir)) for c in range(e.chips)], e, log, t0, worker)
    pooled([("tile", i, ids, blocks, e, e17c, e15, e14, str(run_dir)) for i in range(len(blocks))], e, log, t0, worker)
    rows, prim = tables(run_dir, run17, e, ids, blocks)
    again, old = tile_job(0, ids, blocks, e, e15, e14, run_dir), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in rows:
        if r["t_rel"] == e.t_primary:
            log.info("%s, %s, limits %s: detected %.3f (%.3f to %.3f), %d cases", r["weights"], r["rule"], r["limits"], r["detected"], r["lo"], r["hi"], r["cases"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
