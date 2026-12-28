#!/usr/bin/env python3
"""E17.12: the band with 8, 16 and 32 data columns per checksum column on the inputs of the running network.

Run from the project root:

    python experiments/E17.12/E17_12_group_size.py              (full run)
    python experiments/E17.12/E17_12_group_size.py --smoke      (pipeline check: one chip, two ages, 100 replicates)
    python experiments/E17.12/E17_12_group_size.py --resume results/E17.12/<runstamp>

Needs the runs of E17, E17.2 and E17.6 with partial/. Every size has arrays of its own and limits of its own, which are set at t0 on
development arrays of that size. Outputs per run: results/E17.12/<runstamp>/{config.json, limits.csv, rates.csv, detection.csv, nine.csv,
primary.csv, records/*.npz}, logs/E17.12/E17.12_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the stored input codes

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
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
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
from E17_12_config import E172_RUN, E176_RUN, E17_RUN, MAIN, REFERENCE, SHARES, SIZES, WIDTHS, E1712Config  # noqa: E402

EXP, O, OI = "E17.12", band.OFFSETS.index("p1"), band.OI[band.OFFSETS.index("p1")]
_LAW = None


def array(kind, m, bi, c, W, Xd, e, e15, e14):
    return e17.Array(W, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e.seed_base, 1, m, int(kind == "use"), bi, c]))


def job(kind, m, bi, blocks, e, e15, e14, run17, runs):
    """dev: window statistics of healthy development arrays at t0 over their width. use: those of the evaluation, with the faults, mean squares and
    the factor of the law."""
    b, w, nw = blocks[bi], e15.window, math.prod(e15.cal_runs if kind == "dev" else e15.eval_runs) // e15.window
    W, Xd = band._D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]], np.load(run17 / "partial" / "design.npz")[f"{kind}{bi}"] / 255.0
    K = b[3] // m
    if kind == "dev":
        out = np.zeros((e.dev_chips, nw, K, 2), np.float32)
        for c in range(e.dev_chips):
            P, A = np.load(run17 / "partial" / f"dev_{c}.npz"), array(kind, m, bi, c, W, Xd, e, e15, e14)
            A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, m, 0, bi, c, 0]))
            Xs, X = P[f"store_0_{bi}"] / 255.0, P[f"use_0_{bi}"] / 255.0
            k = e17.renewal(A, 1.0, Xs[:e15.n_learn], Xs[e15.n_learn:], e.corr)
            cs, s, *_ = A.healthy(X, A.read(1.0), False)
            out[c] = e17.three(A.statistics(X, cs, s, k, slice(None))[OI] / band.shrunk(k["all"][OI]), w)[..., :2]
        return {"cal": out}
    n = (len(e.t), e.chips)
    H, F, ms, rho, group, law = np.zeros(n + (nw, K, 2), np.float32), np.zeros(n + (nw, len(FAULTS), 2), np.float32), np.zeros(n + (K,)), np.zeros(n), np.zeros(e.chips, np.int32), None
    for d in range(e.chips):
        c = e.first_chip + d
        P, A = np.load(runs["E17.2" if c < 16 else "E17.6"] / "partial" / f"chip_{c}.npz"), array(kind, m, bi, c, W, Xd, e, e15, e14)
        law = law or band.Law(W.astype(np.float64), A.p, A.q, _LAW, e.t, e.law_draws, e14, e15, E9Config(), (e.seed_base, 5, m, bi))
        fp = e142m.sites(bi, c, A.R, K, m, dataclasses.replace(E151Config(), seed_base=e.seed_base + 3), dataclasses.replace(E142Config(), seed_base=e.seed_base + 3))
        i17 = [band.E172Config().t.index(t) for t in e.t]
        stores = [P[f"store_{i}_{bi}"] / 255.0 for i in i17]
        group[d], rho[:, d] = fp["g"], [math.sqrt(law.variance(X, ti, True) / law.variance(stores[0], 0, True)) for ti, X in enumerate(stores)]
        for ti, t in enumerate(e.t):
            A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, m, 1, bi, c, ti]))
            Xs, X = stores[ti], P[f"use_{i17[ti]}_{bi}"] / 255.0
            k = e17.renewal(A, max(t / 2.0, 1.0), Xs[:e15.n_learn], Xs[e15.n_learn:], e.corr)
            ms[ti, d], S = k["all"][OI], A.read(t)
            s0 = band.shrunk(ms[0, d])
            cs, s, cd, ck, _ = A.healthy(X, S, False)
            H[ti, d] = e17.three(A.statistics(X, cs, s, k, slice(None))[OI] / s0, w)[..., :2]
            for fi, f in enumerate(FAULTS):
                X_, cg, sg = A.group(X, S, f, fp, cd, ck, None)
                F[ti, d, :, fi] = e17.three(A.statistics(X_, cg, sg, k, slice(fp["g"], fp["g"] + 1))[OI] / s0[fp["g"]], w)[:, 0, :2]
    return {"healthy": H, "faulty": F, "ms": ms, "rho": rho, "group": group}


def worker(arg):
    kind, m, i, *rest, run_dir = arg
    out = run_dir / "records" / f"{kind}{m}_{i}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    blocks, e, e15, e14, run17, runs = rest
    rec = job(kind, m, i, blocks[kind], e, e15, dataclasses.replace(e14, m=m), run17, runs)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def limits(run_dir, T, m, alpha, n_dev):
    """Limits per stage and replicate from the development arrays of one size (replicates x tiles x 3)."""
    L, cal = np.full((len(T.Wd), len(T.su), 3), np.inf), [np.load(run_dir / "records" / f"dev{m}_{i}.npz")["cal"] for i in range(n_dev)]
    for s in T.stages:
        ids = [i for i in range(n_dev) if T.sd[i] == s]
        own = np.concatenate([np.full(cal[i][..., 0].size, i) for i in ids])
        for k in (0, 1):
            L[:, T.su == s, k] = e17.weighted_quantile(np.concatenate([cal[i][..., k].ravel() for i in ids]), own, T.Wd, 1.0 - alpha)[:, None]
    return L


def tables(run_dir, run17, e, e17c, e15, J, log):
    use, dev, rows, V = J["blocks"]["use"], J["blocks"]["dev"], {k: [] for k in ("limits", "rates", "detection", "nine")}, {}
    T = e17.Tables(run17, dataclasses.replace(e17c, n_boot=e.n_boot), e15, {"dev": dev, "use": use}, J["tiles"], J["checks"])
    T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    put = lambda name, key, v, col: rows[name].append({**key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731
    for m in SIZES:
        L = {s: limits(run_dir, T, m, a, len(dev)) for s, a in SHARES.items()}
        rows["limits"] += [{"columns": m, "limits": n, "stage": s, "running_sum": float(x[0, T.su == s][0, 0]), "sum_of_squares": float(x[0, T.su == s][0, 1])} for n, x in L.items() for s in T.stages]
        R = [dict(np.load(run_dir / "records" / f"use{m}_{b}.npz")) for b in range(len(use))]
        for width in WIDTHS:
            for ti, t in enumerate(e.t):
                q = [e1710.width_of(width, z["ms"][ti], z["ms"][0], z["rho"][ti]) for z in R]
                H = [e1710.scaled(z["healthy"][ti], np.broadcast_to(v[:, None], z["healthy"][ti].shape[:-1])) for z, v in zip(R, q)]
                F = [e1710.scaled(z["faulty"][ti], np.broadcast_to(v[np.arange(len(v)), z["group"]][:, None, None], z["faulty"][ti].shape[:-1])) for z, v in zip(R, q)]
                e1710.evaluate(T, L, H, F, e, put, {"columns": m, "width": width, "t_rel": t}, V, levels={"matched": e.alpha_window, "matched_tile": e.alpha_window * m / REFERENCE})
        log.info("tables: %d columns", m)
    G = lambda m, lim, what, t=e.t_primary: V[m, MAIN, t, lim, what]  # noqa: E731
    at, last = f"{MAIN}, t/t0 = {e.t_primary:g}", e.t[-1]
    claims = [(f"nine faults at the same number of healthy reports per tile, {m} columns minus {REFERENCE}, {at}", G(m, "matched_tile", "nine") - G(REFERENCE, "matched_tile", "nine")) for m in SIZES if m != REFERENCE]
    claims += [(f"healthy windows reported over the network, limits of t0, {m} columns minus {REFERENCE}, {MAIN}, t/t0 = {last:g}", G(m, "full", "rate", last) - G(REFERENCE, "full", "rate", last)) for m in SIZES if m != REFERENCE]
    rows["primary"] = e1710.claims_table(claims, e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def main() -> int:
    global _LAW
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.12")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, runs, run17 = E1712Config(), {"E17.2": ROOT / E172_RUN, "E17.6": ROOT / E176_RUN}, ROOT / E17_RUN
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261379, chips=1, dev_chips=2, t=(1.0, 1e4), n_boot=100)
    own = ("E17.12/E17_12_group_size.py", "E17.12/E17_12_config.py", "E17.12/E17_12_protocol.md", "E17.12/independent/e1712_check.py", "E17.10/E17_10_renewal_interval.py", "E17.10/E17_10_config.py", "E17.7/E17_7_tile_median.py",
           "E17.7/E17_7_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in (run17, *runs.values())])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.12: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_12": dataclasses.asdict(e), "runs": {"E17": run17.name, **{k: v.name for k, v in runs.items()}}, "sizes": SIZES, "widths": WIDTHS, "shares": SHARES, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(SIZES)} group sizes, {len(e.t)} ages, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    blocks = {k: [tuple(b) for b in J["blocks"][k]] for k in ("dev", "use")}
    band._D = e17.Design(e17c, e14, e15)
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e.t))
    _LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("network and law ready (%.0f s)", time.perf_counter() - t0)
    common = (blocks, e, e15, e14, run17, runs, run_dir)
    pooled([(k, m, i, *common) for m in SIZES for k in ("dev", "use") for i in range(len(blocks[k]))], e, log, t0, worker)
    rows = tables(run_dir, run17, e, e17c, e15, J, log)
    f = run_dir / "records" / f"use{SIZES[0]}_0.npz"
    old = dict(np.load(f))
    f.rename(f.with_name("first.npz"))
    worker(("use", SIZES[0], 0, *common))
    log.info("R2: one tile computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in np.load(f).items()))
    f.with_name("first.npz").unlink()
    for r in rows["rates"]:
        if r["part"] == "network":
            log.info("%s columns, %s, limits %s, t/t0 %g: healthy windows reported %.4f (%.4f to %.4f)", r["columns"], r["width"], r["limits"], r["t_rel"], r["windows_reported"], r["lo"], r["hi"])
    for r in rows["nine"]:
        log.info("%s columns, %s, limits %s, t/t0 %g: nine faults %.4f (%.4f to %.4f)", r["columns"], r["width"], r["limits"], r["t_rel"], r["nine_tiles"], r["lo"], r["hi"])
    for r in rows["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
