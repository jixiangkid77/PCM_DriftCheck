#!/usr/bin/env python3
"""E17.9: the comparisons of E14.6, E16.4, E17, E17.3, E17.4, E17.7 and E17.8 on 976 arrays instead of 488.

Run from the project root:

    python experiments/E17.9/E17_9_more_arrays.py              (full run)
    python experiments/E17.9/E17_9_more_arrays.py --smoke      (pipeline check: one new chip, 100 replicates)
    python experiments/E17.9/E17_9_more_arrays.py --resume results/E17.9/<runstamp>

Needs the runs of E17, E17.2 and E17.6 with partial/ and records/, the records of E17.3, E17.4, E17.8, E16.4, E16.5 and E14.6, and the tables of E17.7. The jobs and tables are
those of the experiments named above; only the chips differ. Outputs per run: results/E17.9/<runstamp>/{config.json, summary.csv,
claims.csv, <part>/*.csv, <part>/records/*.npz}, logs/E17.9/E17.9_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the stored input codes

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
import E14_6_row_reads as e146  # noqa: E402
from E14_6_config import E146Config  # noqa: E402
from E15_config import OFFSETS as ALL_OFFSETS  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
import E16_4_read_noise as e164  # noqa: E402
from E16_4_config import E164Config  # noqa: E402
import E16_5_more_arrays as e165  # noqa: E402
from E17_config import ARMS, MAIN_ARM, RULES as RULES_17  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_3_fault_before_renewal as e173  # noqa: E402
from E17_3_config import E173Config  # noqa: E402
import E17_4_online_width as e174  # noqa: E402
from E17_4_config import E174Config  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E17_7_config import E177Config  # noqa: E402
import E17_8_shared_converter as e178  # noqa: E402
from E17_8_config import E178Config  # noqa: E402
from E17_9_config import CENTRES, E146_RUN, E164_RUN, E165_RUN, E172_RUN, E173_RUN, E174_RUN, E176_RUN, E177_RUN, E178_RUN, E17_RUN, PARTS, E179Config  # noqa: E402

EXP = "E17.9"
# axis of the chips in the records of a tile
AXES = {"E17.2": {"healthy": 2, "faulty": 2, "ms": 2, "rho": 3, "group": 0}, "online": {"differ": 1, "size": 1, "faulty": 1},
        "renewal": {"faulty": 2, "ms": 1}, "shared": {"windows": 2, "ms": 1}, "noise": {"healthy": 2, "faulty": 2, "ms": 2, "group": 0}, "reads": {"stats": 2}}
JOINED = ("online", "renewal", "shared")                 # parts whose earlier chips are read from the earlier run
AI, OIS = [x[0] for x in ARMS].index(MAIN_ARM), [ALL_OFFSETS.index(next(r[1] for r in RULES_17 if r[0] == c)) for c in CENTRES]


# ---------------------------------------------------------------------------
# files of the chips under one roof
# ---------------------------------------------------------------------------

def link(src, dst):
    if not dst.exists():
        dst.symlink_to(os.path.relpath(src, dst.parent))


def all_chips(runs, top):
    """A run of E17 with the chips 0 to 23: inputs of the tiles, and the factor of the law per chip as in the files of E17.2."""
    a, b = top / "E17", top / "law"
    for d in (a / "partial", a / "records", b / "records"):
        d.mkdir(parents=True, exist_ok=True)
    for p in (runs["E17"] / "partial").iterdir():
        link(p, a / "partial" / p.name)
    for p in (runs["E17"] / "records").iterdir():
        link(p, a / "records" / p.name)
    for n in ("limits.csv", "config.json"):
        link(runs["E17"] / n, a / n)
    for k in ("E17.2", "E17.6"):
        for p in (runs[k] / "partial").glob("chip_*.npz"):
            link(p, a / "partial" / p.name.replace("chip", "use"))
    for p in sorted((runs["E17.2"] / "records").glob("law_*.npz")):
        x = np.load(p)["rho17"]
        more = [np.load(runs[k] / "records" / p.name.replace("law", "tile"))["rho"] for k in ("E17.2", "E17.6")]
        more = np.concatenate(more, axis=-1)
        y = np.full((*x.shape[:-1], x.shape[-1] + more.shape[-1]), np.nan)
        y[..., :x.shape[-1]], y[AI, ..., x.shape[-1]:] = x, more
        np.savez(b / "records" / p.name, rho17=y)
    return a, b


def join(files, axes, out):
    """Records of a tile from several runs, one after the other along the axis of the chips."""
    z = [np.load(f) for f in files]
    np.savez(out, **{k: np.concatenate([x[k] for x in z], axis=a) for k, a in axes.items()})


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def centre_job(bi, blocks, e, e17c, e15, e14, run17, runs):
    """E17's rules of the arm timed on the chips of E17.2 and E17.6: windows of the healthy groups and of the nine faults over the spread per
    group of the last renewal."""
    Wb, Xd = band.tile(bi, blocks, run17, e15, e14)
    K, w, nw, HARM = Wb.shape[1] // e14.m, e15.window, e15.eval_runs[0] * e15.eval_runs[1] // e15.window, e17.HARM
    H, F = np.zeros((len(CENTRES), len(e.t), e.chips, nw, K, 2), np.float32), np.zeros((len(CENTRES), len(e.t), e.chips, nw, len(HARM), 2), np.float32)
    for d in range(e.chips):
        c = e.first_chip + d
        P = np.load((runs["E17.2"] if c < 16 else runs["E17.6"]) / "partial" / f"chip_{c}.npz")
        A = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e17c.seed_base, 1, 1, bi, c]))
        fp = e142m.sites(bi, c, A.R, K, A.m, dataclasses.replace(E151Config(), seed_base=e17c.seed_base), dataclasses.replace(E142Config(), seed_base=e17c.seed_base))
        for ti, t in enumerate(e.t):
            A.rng = np.random.default_rng(np.random.SeedSequence([e17c.seed_base, 2, 1, bi, c, e17c.t.index(t)]))
            Xs, X = P[f"store_{ti}_{bi}"] / 255.0, P[f"use_{ti}_{bi}"] / 255.0
            k = e17.renewal(A, max(t / 2.0, 1.0), Xs[:e15.n_learn], Xs[e15.n_learn:], ARMS[AI][2])
            S, q = A.read(t), [band.shrunk(k["all"][o]) for o in OIS]
            cs, s, cd, ck, _ = A.healthy(X, S, False)
            u = A.statistics(X, cs, s, k, slice(None))
            for i, o in enumerate(OIS):
                H[i, ti, d] = e17.three(u[o] / q[i], w)[..., :2]
            for fi, f in enumerate(HARM):
                X_, cg, sg = A.group(X, S, f, fp, cd, ck, None)
                u = A.statistics(X_, cg, sg, k, slice(fp["g"], fp["g"] + 1))
                for i, o in enumerate(OIS):
                    F[i, ti, d, :, fi] = e17.three(u[o] / q[i][fp["g"]], w)[:, 0, :2]
    return {"healthy": H, "faulty": F}


def worker(arg):
    part, i, S = arg
    out = S["run_dir"] / part / ("new" if part in JOINED else "records") / f"{i}.npz"
    if out.exists():
        return f"{part}_{i}", 0.0
    t0, (e17c, e15, e14), use, runs, view, e2 = time.perf_counter(), S["plans"], S["use"], S["runs"], S["view"], S["e2"]
    if part == "online":
        rec = e174.tile_job(i, use, E174Config(), e2, e17c, e15, e14, runs["E17"], runs["E17.6"], None)
    elif part == "renewal":
        rec = e173.tile_job(i, use, E173Config(), e2, e17c, e15, e14, runs["E17"], runs["E17.6"], None)
    elif part == "shared":
        e178.E2 = e2
        rec = e178.tile_job(i, use, E178Config(), e17c, e15, e14, runs["E17"], runs["E17.6"], S["lim"])
    elif part == "centre":
        rec = centre_job(i, use, S["e"], e17c, e15, e14, runs["E17"], runs)
    elif part == "noise":
        e164._D = band._D
        rec = e164.tile_job(i, use[i], S["e164"], e17c, e15, e14, view, S["lim"])
    else:
        e146._D = band._D
        kind, b = i.split("_")
        rec = e146.job(kind, (S["dev"][int(b)], int(b), "dev") if kind == "dev" else (use[int(b)], int(b), "use"), S["e146"], e17c, e15, e14, view)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{part}_{i}", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def centre_tables(out, run17, e, e17c, e15, J):
    """False reports with the limits of t0, and the nine faults with them and at 1 % of the healthy windows of every stage."""
    use, rows, V = J["blocks"]["use"], {"rates": [], "nine": [], "detection": []}, {}
    T = e17.Tables(run17, dataclasses.replace(e17c, n_boot=e.n_boot), e15, {"dev": J["blocks"]["dev"], "use": use}, J["tiles"], J["checks"])
    T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    R, pad = [dict(np.load(out / "records" / f"{b}.npz")) for b in range(len(use))], lambda x: np.concatenate([x, x[..., :1]], axis=-1)  # noqa: E731
    put = lambda name, key, v, col: rows[name].append({**key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731
    for i, rule in enumerate(CENTRES):
        L = T.limits(AI, e17.NAMES.index(rule), "stage")
        for ti, t in enumerate(e.t):
            H, key = [r["healthy"][i, ti] for r in R], {"rule": rule, "t_rel": t}
            st = T.by_stage(T.shares([pad(h) for h in H], L))
            for s, v in [(s, st[:, j]) for j, s in enumerate(T.stages)] + [("network", st @ T.stage_w)]:
                put("rates", {**key, "part": s}, v, "windows_reported")
            fac = np.empty((e.n_boot + 1, len(use)))
            for s in T.stages:
                ids = np.nonzero(T.su == s)[0]
                v = [T.level(H[b], L[0, b]).ravel() for b in ids]
                fac[:, ids] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), T.Wu, 1.0 - e.alpha_window)[:, None]
            for fi, f in enumerate(e17.HARM):
                X = [r["faulty"][i, ti, :, :, fi] for r in R]
                V[rule, "t0", ti, f] = T.average(T.shares([pad(x) for x in X], L), "tiles")
                V[rule, "matched", ti, f] = T.average(np.stack([(T.level(x, L[0, b]).ravel()[None] > fac[:, [b]]).mean(axis=1) for b, x in enumerate(X)], axis=1), "tiles")
            for lim in ("t0", "matched"):
                for f in e17.HARM:
                    put("detection", {**key, "limits": lim, "fault": f}, V[rule, lim, ti, f], "tiles")
                put("nine", {**key, "limits": lim}, np.mean([V[rule, lim, ti, f] for f in e17.HARM], axis=0), "nine_tiles")
    for n, r in rows.items():
        net14.write_csv(out / f"{n}.csv", r)
    return rows


def references(run17, law, e, use, t3):
    """E17.8's reference from other chips, here from the chips 0 to 7 of E17."""
    x, top = {}, lambda v: float(np.quantile(np.concatenate(v), 1.0 - e.alpha_cap, method="inverted_cdf"))  # noqa: E731
    P1, T4 = ALL_OFFSETS.index("p1"), E172Config().t
    for b, u in enumerate(use):
        ms, rho = np.load(run17 / "records" / f"ev_{b}.npz")["ms"][AI][:, :, P1], np.load(law / "records" / f"law_{b}.npz")["rho17"][AI, 1, 1]
        for t in t3:
            for k, q in ((t, 1.0), ("law", rho[T4.index(t), :ms.shape[1]])):
                x.setdefault((u[0].split(".")[0], k), []).append(e178.excess(ms[T4.index(t)], ms[0], q))
    return {(s, t): {"cap": top(x[s, "law"]), "typical": float(np.median(np.concatenate(v))), "most": top(v)} for (s, t), v in x.items() if t != "law"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.9")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, new = E179Config(), 8
    runs = {k: ROOT / v for k, v in (("E17", E17_RUN), ("E17.2", E172_RUN), ("E17.6", E176_RUN), ("E17.3", E173_RUN), ("E17.4", E174_RUN), ("E17.7", E177_RUN), ("E17.8", E178_RUN), ("E16.4", E164_RUN), ("E16.5", E165_RUN), ("E14.6", E146_RUN))}
    e17c, e15, e14 = plan17(runs["E17"])
    if args.smoke:
        e, new = dataclasses.replace(e, chips=9, n_boot=100), 1
    b_ = lambda c: dataclasses.replace(c, n_boot=e.n_boot, seed_base=e.seed_base)  # noqa: E731  replicates of this experiment
    e4, e3, e7, e8 = b_(E174Config()), b_(E173Config()), b_(E177Config()), b_(E178Config())
    cn, cr = dataclasses.replace(E164Config(), chips=e.chips, n_boot=e.n_boot), dataclasses.replace(E146Config(), chips=e.chips, n_boot=e.n_boot)
    own = ("E17.9/E17_9_more_arrays.py", "E17.9/E17_9_config.py", "E17.9/E17_9_protocol.md", "E17.9/independent/e179_check.py", "E17.8/E17_8_shared_converter.py", "E17.8/E17_8_config.py", "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py",
           "E17.4/E17_4_online_width.py", "E17.4/E17_4_config.py", "E17.3/E17_3_fault_before_renewal.py", "E17.3/E17_3_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E16.4/E16_4_read_noise.py", "E16.4/E16_4_config.py", "E16.5/E16_5_more_arrays.py", "E16.5/E16_5_config.py", "E16.3/E16_3_computed_width.py", "E16.3/E16_3_config.py",
           "E16.2/E16_2_conversion.py", "E16.2/E16_2_config.py", "E16.1/E16_1_departures.py", "E16.1/E16_1_config.py", "E16/E16_nonideal.py", "E16/E16_config.py", "E14.6/E14_6_row_reads.py", "E14.6/E14_6_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py",
           "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [runs["E17"] / "limits.csv"] + [r / "config.json" for r in runs.values()])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.9: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_9": dataclasses.asdict(e), "runs": {k: v.name for k, v in runs.items()}, "parts": PARTS, "centres": CENTRES, "e16_4": dataclasses.asdict(cn), "e14_6": dataclasses.asdict(cr), "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(PARTS)} parts, {e.chips * 61} arrays each")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use, dev = ([tuple(b) for b in J["blocks"][k]] for k in ("use", "dev"))
    view, law = all_chips(runs, run_dir / "chips")
    for p in PARTS:
        for d in (("new", "records") if p in JOINED else ("records",)):
            (run_dir / p / d).mkdir(parents=True, exist_ok=True)
    band._D = e17.Design(e17c, e14, e15)
    log.info("network ready (%.0f s)", time.perf_counter() - t0)
    lim = limits_of(runs["E17"])
    S = {"run_dir": run_dir, "plans": (e17c, e15, e14), "use": use, "dev": dev, "runs": runs, "view": view, "e": e, "e2": dataclasses.replace(E172Config(), first_chip=16, chips=new), "lim": lim, "e164": cn, "e146": cr}
    n = range(len(use))
    pooled([(p, i, S) for p in ("online", "renewal", "shared", "centre", "noise") for i in n] + [("reads", f"dev_{i}", S) for i in range(len(dev))] + [("reads", f"tile_{i}", S) for i in n], e, log, t0, worker)

    # records of the chips 8 to 23, tile by tile, then the tables of the experiments
    chips2 = run_dir / "chips" / "E17.2"
    (chips2 / "records").mkdir(parents=True, exist_ok=True)
    none = run_dir / "chips" / "none"
    (none / "records").mkdir(parents=True, exist_ok=True)
    cut = lambda p, axes: {k: np.take(np.load(p)[k], np.arange(new), axis=a) for k, a in axes.items()}  # noqa: E731
    for b in n:
        name = f"tile_{b}.npz"
        two = {"E17.6": runs["E17.6"] / "records" / name}
        if args.smoke:
            np.savez(none / "records" / f"six_{b}.npz", **cut(two["E17.6"], AXES["E17.2"]))
            two["E17.6"] = none / "records" / f"six_{b}.npz"
        join([runs["E17.2"] / "records" / name, two["E17.6"]], AXES["E17.2"], chips2 / "records" / name)
        z = np.load(chips2 / "records" / name)
        np.savez(none / "records" / name, **{k: np.take(z[k], [], axis=a) for k, a in AXES["E17.2"].items()})
        for p, k in (("online", "E17.4"), ("renewal", "E17.3"), ("shared", "E17.8")):
            join([runs[k] / "records" / name, run_dir / p / "new" / f"{b}.npz"], AXES[p], run_dir / p / "records" / name)
    log.info("records of the chips joined (%.0f s)", time.perf_counter() - t0)
    cfg, refs = (e4, e3, e7, e8, cn, cr), references(runs["E17"], law, e8, use, e178.T3)
    net14.write_csv(run_dir / "shared" / "references.csv", [{"stage": s, "t_rel": t, **v} for (s, t), v in refs.items()])
    for b in n:
        link(run_dir / "noise" / "records" / f"{b}.npz", run_dir / "noise" / "records" / f"tile_{b}.npz")
    claims_all = tables(run_dir, runs["E17"], chips2, none, law, e.chips, e.chips, cfg, lim, refs, (e17c, e15), J, log)
    centre_tables(run_dir / "centre", runs["E17"], e, e17c, e15, J)
    conditions(run_dir / "conditions", runs, e, use, J)
    log.info("tables of all chips ready (%.0f s)", time.perf_counter() - t0)
    claims_new = tables(*only_new(run_dir, runs, law, new, e.chips, len(use), len(dev)), new, e.chips - 8, cfg, lim, refs, (e17c, e15), J, log)
    log.info("tables of the new chips alone ready (%.0f s)", time.perf_counter() - t0)
    checks(run_dir, runs, e, S, log)
    summary(run_dir, runs, log)
    claims(run_dir, runs, claims_all, claims_new, log)
    for d in ("E17", "new", "none"):                                            # links and parts of the records
        shutil.rmtree(run_dir / "chips" / d)
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


def limits_of(run17):
    """stage -> limits of the two window sums of E17's main rule."""
    with open(run17 / "limits.csv", newline="", encoding="utf-8") as fh:
        return {r["stage"]: (float(r["running_sum"]), float(r["sum_of_squares"])) for r in csv.DictReader(fh) if (r["arm"], r["rule"], r["limits"]) == (MAIN_ARM, "p1_shrunk", "stage")}


def checks(run_dir, runs, e, S, log):
    """R0: the chips that the earlier runs have as well; R2: the first tile once more."""
    same = lambda a, b: a.shape == b.shape and np.allclose(a, b, rtol=1e-6, atol=1e-9)  # noqa: E731
    z, old = np.load(run_dir / "centre" / "records" / "0.npz"), np.load(run_dir / "chips" / "E17.2" / "records" / "tile_0.npz")
    s0 = [band.shrunk(old["ms"][o]) for o in (0, 1)]
    f = [(s0[o] / s0[o][:1])[:, :, None, :, None] for o in (0, 1)]
    ok = [np.allclose(np.stack([z["healthy"][o][..., 0], np.sqrt(z["healthy"][o][..., 1])], -1) * f[o], np.stack([old["healthy"][o][..., 0], np.sqrt(old["healthy"][o][..., 1])], -1), rtol=1e-4) for o in (0, 1)]
    log.info("R0: centre at zero and at the probe on tile 0 equal the records of E17.2 and E17.6: %s", all(ok))
    n8 = np.load(run_dir / "noise" / "records" / "0.npz")
    ref = np.load(runs["E16.4"] / "records" / "tile_0.npz")
    log.info("R0: noise, chips 0 to 7 of tile 0 equal the record of E16.4: %s", all(same(np.take(n8[k], np.arange(8), axis=a), ref[k]) for k, a in (("healthy", 2), ("faulty", 2), ("ms", 2), ("group", 0))))
    r8, ref = np.load(run_dir / "reads" / "records" / "tile_0.npz")["stats"], np.load(runs["E14.6"] / "records" / "tile_0.npz")["stats"]
    log.info("R0: reads, chips 0 to 7 of tile 0 equal the record of E14.6: %s", np.allclose(r8[:, :, :8], ref, equal_nan=True, rtol=1e-6))
    keep = {}
    for p in ("online", "renewal", "shared", "centre", "noise"):
        f = run_dir / p / ("new" if p in JOINED else "records") / "0.npz"
        keep[p] = dict(np.load(f))
        moved = f.with_name("first_0.npz")
        f.rename(moved)
        worker((p, 0, S))
        keep[p] = all(np.array_equal(v, np.load(f)[k]) for k, v in keep[p].items())
        moved.unlink()
    log.info("R2: tile 0 of %s computed again, every record equal: %s", ", ".join(keep), all(keep.values()))


def tables(out, run17, chips2, none, law, n_chips, n_late, cfg, lim, refs, plans, J, log):
    """Tables of the experiments from the records in out/<part>/records and chips2, and their primary claims. n_chips: chips of E17.2 and E17.6;
    n_late: chips of the parts noise and reads."""
    (e4, e3, e7, e8, cn, cr), (e17c, e15), e2 = cfg, plans, dataclasses.replace(E172Config(), chips=n_chips)
    use, n = [tuple(b) for b in J["blocks"]["use"]], len(J["blocks"]["use"])
    cn, cr = dataclasses.replace(cn, chips=n_late), dataclasses.replace(cr, chips=n_late)
    e174.tables(out / "online", run17, chips2, e4, e2, e17c, e15, J)
    e173.tables(out / "renewal", run17, chips2, e3, e2, e17c, e15, J)
    (out / "median").mkdir(exist_ok=True)
    rows, V7 = e177.network({"E17": run17, "E17.2": chips2, "E17.3": out / "renewal", "E17.6": none}, e7, E172Config(), e17c, e15, J, log)
    for name, x in rows.items():
        net14.write_csv(out / "median" / f"{name}.csv", x)
    e178.E2 = e2
    rows, V8 = e178.network(out / "shared", {"E17.2": chips2}, e8, use, list(range(n)), J, lim, refs)
    for name, x in rows.items():
        net14.write_csv(out / "shared" / f"{name}.csv", x)
    e164.tables(out / "noise", law, cn, use, list(range(n)), J["tiles"], J["checks"])
    e146.tables(out / "reads", cr, J["blocks"], J["tiles"], "use")

    ti, W = e7.t.index(e7.t_primary), lambda *k: V8[(*k, "group", "matched", e8.t.index(e8.t_primary))]  # noqa: E731
    first = [V7["nine", e177.MAIN, "before", ti] - V7["nine", w, "before", ti] for w in ("law", "measured")] + [V7["healthy", e177.MAIN, len(e7.t) - 1] - V7["healthy", "law", len(e7.t) - 1]]
    second = [W("law", c, "bits", "before") - W("median", c, "bits", "before") for c in ("across", "tile", "checksum")] + [W("capped", "across", "bits", "before") - W("median", "across", "bits", "before"), W("law", "across", "bits", "before") - W("law", "across", "bits", "after")]
    rd = lambda part: [{k: float(r[k]) for k in ("estimate", "lo", "hi", "p_at_most", "p_holm")} for r in read(out / part / "primary.csv")]  # noqa: E731

    def tested(v):
        p = [e17.p_value(np.round(x, 9)) for x in v]
        return [dict(zip(("estimate", "lo", "hi"), e17.interval(x, e7.level)), p_at_most=a, p_holm=b) for x, a, b in zip(v, p, net14.holm(p))]
    return {"E17.4": rd("online"), "E17.3": rd("renewal"), "E17.7": tested(first), "E17.8": tested(second), "E16.4": rd("noise"), "E14.6": rd("reads")}


def only_new(run_dir, runs, law, new, n_chips, n_tiles, n_dev):
    """Records of the chips that the earlier runs do not have: 16 to 23 of the parts online, renewal, median and shared, 8 to 15 of noise and reads."""
    top = run_dir / "chips" / "new"
    for d in [top / p / "records" for p in (*JOINED, "noise", "reads", "E17.2", "law", "none")]:
        d.mkdir(parents=True, exist_ok=True)
    for b in range(n_tiles):
        name = f"tile_{b}.npz"
        for p in JOINED:
            link(run_dir / p / "new" / f"{b}.npz", top / p / "records" / name)
        z = np.load(runs["E17.6"] / "records" / name)
        np.savez(top / "E17.2" / "records" / name, **{k: np.take(z[k], np.arange(new), axis=a) for k, a in AXES["E17.2"].items()})
        np.savez(top / "none" / "records" / name, **{k: np.take(z[k], [], axis=a) for k, a in AXES["E17.2"].items()})
        for p in ("noise", "reads"):
            z = np.load(run_dir / p / "records" / name)
            np.savez(top / p / "records" / name, **{k: np.take(z[k], np.arange(8, n_chips), axis=a) for k, a in AXES[p].items()})
        np.savez(top / "law" / "records" / f"law_{b}.npz", rho17=np.load(law / "records" / f"law_{b}.npz")["rho17"][..., 8:])
    for b in range(n_dev):
        link(run_dir / "reads" / "records" / f"dev_{b}.npz", top / "reads" / "records" / f"dev_{b}.npz")
    return top, runs["E17"], top / "E17.2", top / "none", top / "law"


def conditions(out, runs, e, use, J):
    """The comparison at the renewal of E17.8 (median of the measured growth above cap times the law) under the conditions of E16.5, on its 549 arrays."""
    out.mkdir(exist_ok=True)
    layer, su = [b[0] for b in use], np.array([b[0].split(".")[0] for b in use])
    tw, W = np.array([J["tiles"][n] / layer.count(n) for n in layer]), e17.resamples(su, e.n_boot, [e.seed_base, 11, 2])
    cap = {r["stage"]: float(r["cap"]) for r in read(runs["E17.8"] / "references.csv")}
    before = {(r["run"], r["condition"], float(r["t_rel"])): float(r["tiles_reported_at_the_renewal"]) for r in read(runs["E17.8"] / "conditions.csv") if r["width"] == "law"}
    R, t, rows = [np.load(runs["E16.5"] / "records" / f"tile_{b}.npz") for b in range(len(use))], (1.0, 1e2, 1e4, 1e6), []
    R = [{k: z[k] for k in ("ms", "first", "law")} for z in R]
    for ci, (run, _, name, *_) in enumerate(e165.CASES):
        for ti, x in enumerate(t):
            v = np.array([(e178.excess(z["ms"][ci, ti, :, 0], z["first"][ci, :, 0], z["law"][ti]) > cap[s]).mean() for z, s in zip(R, su)])
            rows.append({"run": run, "condition": name, "t_rel": x, **dict(zip(("tiles_reported", "lo", "hi"), e17.interval((W @ (tw * v)) / (W @ tw), e.level))), "with_244_arrays": before.get((run, name, x), "")})
    net14.write_csv(out / "tiles.csv", rows)


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def claims(run_dir, runs, every, new, log):
    """The primary claims of the experiments: on all arrays, before, and on the new chips alone; Holm within an experiment."""
    rows, side = [], lambda r: float(np.sign(float(r["lo"]))) if float(r["lo"]) * float(r["hi"]) > 0 else 0.0  # noqa: E731
    for name in every:
        for w, r, x in zip(read(runs[name] / "primary.csv"), every[name], new[name]):
            rows.append({"experiment": name, "id": w["id"], "claim": w["claim"], **r, **{f"before_{k}": float(w[k]) for k in ("estimate", "lo", "hi")}, **{f"new_chips_{k}": x[k] for k in ("estimate", "lo", "hi", "p_at_most", "p_holm")},
                         "same_side_as_before": int(side(r) == side(w)), "same_side_on_the_new_chips": int(side(x) == side(w))})
    net14.write_csv(run_dir / "claims.csv", rows)
    for r in rows:
        log.info("%s %s, %s: %+.4f (%+.4f to %+.4f), Holm %.4f; before %+.4f (%+.4f to %+.4f); new chips %+.4f (%+.4f to %+.4f)%s", r["experiment"], r["id"], r["claim"], r["estimate"], r["lo"], r["hi"], r["p_holm"], r["before_estimate"], r["before_lo"], r["before_hi"],
                 r["new_chips_estimate"], r["new_chips_lo"], r["new_chips_hi"], "" if r["same_side_as_before"] and r["same_side_on_the_new_chips"] else "; not on the same side of zero")


def summary(run_dir, runs, log):
    """The numbers of the earlier tables beside those of this run."""
    rd, sets = read, (("online", "rates.csv", runs["E17.4"], "windows_reported", ("rule", "t_rel", "part"), lambda r: r["part"] == "network"),
            ("online", "phases.csv", runs["E17.4"], "matched_tiles", ("rule", "t_rel", "fault", "phase"), lambda r: r["fault"] == "nine"),
            ("online", "exact.csv", runs["E17.4"], "value", ("quantity", "t_rel"), lambda r: True),
            ("renewal", "nine.csv", runs["E17.3"], "nine_tiles", ("rule", "fault_present", "limits", "t_rel"), lambda r: True),
            ("median", "nine.csv", runs["E17.7"], "matched_tiles", ("width", "fault_present", "t_rel"), lambda r: True),
            ("shared", "healthy.csv", runs["E17.8"], "group_windows", ("width", "t_rel", "limits"), lambda r: r["limits"] == "t0"),
            ("shared", "detection.csv", runs["E17.8"], "group_windows", ("width", "t_rel", "columns", "fault", "fault_present", "limits"), lambda r: r["fault"] == "bits" and r["limits"] == "matched"),
            ("centre", "nine.csv", runs["E17"], "nine_tiles", ("rule", "limits", "t_rel"), lambda r: r["limits"] == "matched"),
            ("noise", "rates.csv", runs["E16.4"], "windows_reported", ("new_in_every_input", "width", "part", "t_rel"), lambda r: r["part"] == "network"),
            ("noise", "detection.csv", runs["E16.4"], "tiles", ("new_in_every_input", "width", "fault", "t_rel"), lambda r: r["fault"] == "nine"),
            ("reads", "detection.csv", runs["E14.6"], "arrays", ("fault", "converters", "compared", "t_rel"), lambda r: r["compared"] == "rows+weights"),
            ("reads", "healthy.csv", runs["E14.6"], "arrays", ("converters", "compared", "t_rel"), lambda r: r["compared"] == "rows+weights"))
    rows = []
    for part, name, old, col, by, keep in sets:
        before = {tuple(r[k] for k in by): r for r in rd(old / name) if (part != "centre" or r.get("arm", MAIN_ARM) == MAIN_ARM)}
        lo, hi = (k for k in rd(run_dir / part / name)[0] if k in ("lo", "hi", f"{col}_lo", f"{col}_hi", "matched_lo", "matched_hi") and (part != "online" or name != "phases.csv" or k.startswith("matched")))
        for r in rd(run_dir / part / name):
            if keep(r):
                q = before.get(tuple(r[k] for k in by))
                rows.append({"part": part, "table": name, "case": ", ".join(r[k] for k in by), "value": float(r[col]), "lo": float(r[lo]), "hi": float(r[hi]), "with_488_arrays": float(q[col]) if q else ""})
    net14.write_csv(run_dir / "summary.csv", rows)
    d = [abs(r["value"] - r["with_488_arrays"]) for r in rows if r["with_488_arrays"] != ""]
    out = sum(not r["lo"] <= r["with_488_arrays"] <= r["hi"] for r in rows if r["with_488_arrays"] != "")
    log.info("summary: %d numbers, %d with an earlier value; largest difference %.4f, %d earlier values outside the new interval", len(rows), len(d), max(d), out)


if __name__ == "__main__":
    sys.exit(main())
