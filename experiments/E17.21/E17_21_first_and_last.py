#!/usr/bin/env python3
"""E17.21: healthy windows that the band reports in the first and the last matrix of both networks, on 500 or more arrays of each.

Run from the project root:

    python experiments/E17.21/E17_21_first_and_last.py              (full run)
    python experiments/E17.21/E17_21_first_and_last.py --smoke      (pipeline check: two sets of inputs, two arrays per tile)
    python experiments/E17.21/E17_21_first_and_last.py --resume results/E17.21/<runstamp>

Needs the runs named in the configuration. Outputs per run: results/E17.21/<runstamp>/{config.json, limits.csv, healthy.csv, primary.csv, partial/*.npz,
records/*.npz}, logs/E17.21/E17.21_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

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
from E9_config import E9Config  # noqa: E402
from E11_config import E11Config, VARIANTS as E11_VARIANTS  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
import E14_7_accuracy_cost as e147  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_1_fault_cost as e181  # noqa: E402
from E14_12_config import MATRICES, RULES, SHARES, E1412Config  # noqa: E402
import E14_12_first_and_last as e1412  # noqa: E402
from E17_21_config import E1412_RUN, E17_RUN, FIRST_SET, SIZES, E1721Config  # noqa: E402

EXP, CORR, AGES, C18 = "E17.21", e1412.CORR, e1412.AGES, e1412.C18
_M, _SIZES = [], {}


class Matrix(e1412.Matrix):
    """A matrix of E14.12 without faults."""

    def sites(self, c):
        return []


def inputs(M, c, ti, t, run_dir):
    """Stored inputs and inputs in use of every tile for the set c (a chip in the classifiers) at the age t, as in E14.12."""
    if not M.last:
        return M.inputs(1, c, None)(0)
    place = ROOT / E1412_RUN if t in M.e.t else run_dir                                              # E14.12 has the two ages t0 and 10^4 t0
    return e1412.Matrix.inputs(M, 1, c, place)(M.e.t.index(t) if t in M.e.t else ti)


def free_job(net, c, ti, e):
    """Inputs of the classifier on a chip at an age that E14.12 does not have."""
    r = e1412.free_job(net, 1, c, ti, dataclasses.replace(_M[0].e, t=e.t))
    return {k: r[k] for k in ("store", "use", "ref", "label")}


def array_job(i, c, n, e, run_dir):
    """n arrays of every tile of a matrix with the inputs of one set: window sums over the width of t0 (ages x centres x draws x groups x windows x 2), mean
    squares (ages x centres x draws x groups) and the variance of the law (ages x tiles)."""
    M = _M[i]
    w, nw, G, nt = M.e15.window, math.prod(M.e15.eval_runs) // M.e15.window, len(M.of_group), len(e.t)
    H, ms, law, first = np.zeros((nt, 2, n, G, nw, 2), np.float32), np.zeros((nt, 2, n, G)), np.zeros((nt, len(M.tiles))), {}
    for ti, t in enumerate(e.t):
        Xs, Xu = inputs(M, c, ti, t, run_dir)
        for b in range(len(M.tiles)):
            on = M.of_group == b
            law[ti, b] = M.law[b].variance(Xs[b], ti, True if M.net == "resnet" else 0)
            for d in range(n):
                A = e1412.Tile(M, b, np.random.SeedSequence([e.seed_base, 1, i, c, b, d]))
                A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, i, c, b, d, ti]))
                k = A.renew_timed(max(t / 2.0, 1.0), None, Xs[b][M.e15.n_learn:], CORR)
                s0 = first.setdefault((b, d), band.shrunk(k["all"]))
                y, s, *_ = A.healthy(Xu[b], A.read(t), False)
                H[ti, :, d, on] = np.stack([e17.three(v / z, w)[..., :2].transpose(1, 0, 2) for v, z in zip(A.statistics(Xu[b], y, s, k, slice(None)), s0)]).swapaxes(0, 1)
                ms[ti, :, d, on] = k["all"].T
    return {"healthy": H, "ms": ms, "law": law}


def worker(arg):
    kind, name, *rest, run_dir = arg
    out = run_dir / ("partial" if kind == "free" else "records") / f"{name}.npz"
    if out.exists():
        return name, 0.0
    t0 = time.perf_counter()
    rec = free_job(*rest) if kind == "free" else array_job(*rest, run_dir)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return name, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def development(M, e):
    """Windows of the development arrays at t0 per centre and the cluster of each: tiles of the first stage, or chips (E14.12); replicates of the clusters."""
    if M.i == 0:
        blocks = json.loads((ROOT / E17_RUN / "partial" / "blocks.json").read_text(encoding="utf-8"))["blocks"]["dev"]
        on, ai = [b for b, x in enumerate(blocks) if x[0].split(".")[0] == "layer1"], [a[0] for a in ARMS].index(MAIN_ARM)
        cal = [np.load(ROOT / E17_RUN / "records" / f"cal_{b}.npz")["cal"][ai] for b in on]
        x = [np.concatenate([v[e17.NAMES.index(o)][..., :2].reshape(-1, 2) for v in cal]) for o in ("p1_shrunk", "none_shrunk")]
        own = np.concatenate([np.full(v[0][..., 0].size, i) for i, v in enumerate(cal)])
        n = len(on)
    else:
        Z = [np.load(ROOT / E1412_RUN / "records" / f"dev_{M.i}_{c}.npz")["healthy"] for c in range(M.e.chips)]
        x, own, n = [np.concatenate([z[o].reshape(-1, 2) for z in Z]) for o in (0, 1)], np.concatenate([np.full(z[0, ..., 0].size, c) for c, z in enumerate(Z)]), len(Z)
    return x, own, e17.resamples(np.zeros(n, int), e.n_boot, [e.seed_base, 11, M.i])


def nested(sets, draws, e, i):
    """Replicates x sets x draws: sets of inputs drawn again, and the arrays within every set drawn again."""
    rng, W = np.random.default_rng(np.random.SeedSequence([e.seed_base, 12, i])), np.ones((e.n_boot + 1, sets, draws))
    for r in range(1, e.n_boot + 1):
        for s in rng.integers(sets, size=sets):
            W[r, s] += np.bincount(rng.integers(draws, size=draws), minlength=draws)
    W[1:] -= 1.0
    return W


def tables(run_dir, e, log):
    rows, V = {k: [] for k in ("limits", "healthy")}, {}
    put = lambda v: dict(zip(("reported", "lo", "hi"), e17.interval(v, e.level)))  # noqa: E731
    for M in _M:
        sets, n = _SIZES[M.i]
        Z = [np.load(run_dir / "records" / f"m{M.i}_{c}.npz") for c in sets]
        x, own, Wd = development(M, e)
        W = nested(len(sets), n, e, M.i).reshape(len(Wd), -1)
        L = {(o, s): np.stack([e17.weighted_quantile(x[o][:, q], own, Wd, 1.0 - a) for q in (0, 1)], axis=1) for o in (0, 1) for s, a in SHARES.items()}
        for (o, s), v in L.items():
            rows["limits"].append({"network": M.net, "matrix": M.name, "centre": ("probe", "zero")[o], "limits": s, "windows": len(own), "running_sum": float(v[0, 0]), "sum_of_squares": float(v[0, 1])})
        for rule, centre, width in RULES:
            o = ("probe", "zero").index(centre)
            for ti, t in enumerate(e.t):
                v = np.ones((len(sets), n, len(M.of_group)))
                if width != "t0":
                    for c, z in enumerate(Z):
                        for b in range(len(M.tiles)):
                            g = M.of_group == b
                            v[c][:, g] = e177.inverse(width, z["ms"][ti, o][:, g], z["ms"][0, o][:, g], np.full(n, math.sqrt(z["law"][ti, b] / z["law"][0, b])))
                H = np.stack([z["healthy"][ti, o] for z in Z]) * np.stack([v, v * v], axis=-1)[:, :, :, None].astype(np.float32)                                     # sets x draws x groups x windows x 2
                for s in SHARES:
                    u, back = np.unique(L[o, s].astype(np.float32), axis=0, return_inverse=True)
                    one = np.stack([((H[..., 0] > a) | (H[..., 1] > b)).mean(axis=(2, 3)).ravel() for a, b in u])                                                     # pairs of limits x arrays
                    V[M.i, rule, s, ti] = q = (W * one[back.ravel()]).sum(axis=1) / W.sum(axis=1)
                    rows["healthy"].append({"network": M.net, "matrix": M.name, "t_rel": t, "rule": rule, "limits": s, "arrays": H.shape[0] * n * len(M.tiles), "groups": int(np.prod(H.shape[:3])), **put(q)})
            for s in SHARES:
                V[M.i, rule, s] = q = np.max([V[M.i, rule, s, ti] for ti in range(len(e.t))], axis=0)
                rows["healthy"].append({"network": M.net, "matrix": M.name, "t_rel": "largest", "rule": rule, "limits": s, "arrays": len(sets) * n * len(M.tiles), "groups": len(sets) * n * len(M.of_group), **put(q)})
        log.info("tables: %s", M.name)
    rows["primary"] = e1710.claims_table([(f"{M.net}, {M.name}: healthy windows reported, width {M.width}, limits quarter, largest of the ages, minus {e.kept:g}", V[M.i, M.width, "quarter"] - e.kept) for M in _M], e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.21")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e12 = E1721Config(), E1412Config()
    if args.smoke:
        e = dataclasses.replace(e, n_boot=100, t=(1.0, 1e4))
    runs, plan3 = [ROOT / E17_RUN, ROOT / E1412_RUN], plan17(ROOT / E17_RUN)
    own = ("E17.21/E17_21_first_and_last.py", "E17.21/E17_21_config.py", "E17.21/E17_21_protocol.md", "E17.21/independent/e1721_check.py", "E14.12/E14_12_first_and_last.py", "E14.12/E14_12_config.py", "E14.7/E14_7_accuracy_cost.py", "E14.7/E14_7_config.py", "E14.7/E14_7_layer.c",
           "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.7/E17_7_tile_median.py", "E17.10/E17_10_renewal_interval.py", "E17.16/E17_16_partial_tiles.py", "E17.16/E17_16_config.py", "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c",
           "E18.1/E18_1_fault_cost.py", "E18.1/E18_1_config.py", "E14.4/E14_4_costly_faults.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs] + [runs[0] / "partial" / "blocks.json"] + sorted((runs[0] / "records").glob("cal_*.npz")) + sorted((runs[1] / "records").glob("dev_*.npz")) + [runs[1] / "partial" / f"free_{net}_1_{c}_{k}.npz" for net, a in (("resnet", 8), ("vit", 0)) for c in range(a, a + 8) for k in (0, 1)]
                           + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")] + [ROOT / "data" / "E14" / n for n in ("weights_hwa.npz", "test_set.npz")])
    if None in h0.values() and not args.smoke:
        print("E17.21: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_21": {k: v for k, v in dataclasses.asdict(e).items() if k != "workers"}, "sizes": SIZES, "first_set": FIRST_SET, "matrices": MATRICES, "rules": RULES, "shares": SHARES, "corr": CORR, "runs": [E17_RUN, E1412_RUN], "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, "healthy arrays of the first and the last matrix of both networks")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    e17c, e15, e14 = plan3
    e147._LIB, e18._LIB = e147.compiled(), e18.compiled()
    D17, D18 = e17.Design(e17c, e14, e15), e18.Design(C18, e14, e15)
    band._D = e147._D = D17
    e18._D = e181._D = D18
    _M[:] = [Matrix(i, D17 if m[0] == "resnet" else D18, plan3, e12) for i, m in enumerate(MATRICES)]
    e1412._M[:] = _M
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e.t))
    laws = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    for M in _M:
        A = [e1412.Tile(M, b, np.random.SeedSequence([0])) for b in range(len(M.tiles))]
        M.law = [(band.Law if M.net == "resnet" else e18.Law)(a.W, a.p, a.q, laws, e.t, C18.law_draws, e14, e15, E9Config(), (e12.seed_base, 5, M.i, b)) for b, a in enumerate(A)]
    for i, sets, n in SIZES:
        a = FIRST_SET if i == 0 else _M[i].chips[0]
        _SIZES[i] = (list(range(a, a + (2 if args.smoke else sets))), 2 if args.smoke else n)
    log.info("networks and laws ready: %s (%.0f s)", "; ".join(f"{M.name} {len(M.tiles)} tiles, {len(_SIZES[M.i][0])} sets of inputs x {_SIZES[M.i][1]} arrays" for M in _M), time.perf_counter() - t0)
    pooled([("free", f"free_{M.net}_1_{c}_{ti}", M.net, c, ti, e, run_dir) for M in _M if M.last for c in _SIZES[M.i][0] for ti, t in enumerate(e.t) if t not in e12.t], e, log, t0, worker) if any(t not in e12.t for t in e.t) else None
    pooled([("arrays", f"m{M.i}_{c}", M.i, c, _SIZES[M.i][1], e, run_dir) for M in _M for c in _SIZES[M.i][0]], e, log, t0, worker)
    r, old = e1412.tile_job(3, 0, e12, ROOT / E1412_RUN), np.load(ROOT / E1412_RUN / "records" / "tile_3_0.npz")
    log.info("R0: classifier of the transformer on chip 0 as in E14.12, windows at t0 and 10^4 t0, every record equal: %s", all(np.array_equal(r[f"healthy_{k}"], old[f"healthy_{k}"]) for k in (0, 1)))
    a, b = array_job(1, _SIZES[1][0][0], _SIZES[1][1], e, run_dir), np.load(run_dir / "records" / f"m1_{_SIZES[1][0][0]}.npz")
    log.info("R2: first set of the classifier of the ResNet-18 computed again, every record equal: %s", all(np.array_equal(a[k], b[k]) for k in b))
    for name, x in tables(run_dir, e, log).items():
        for q in x:
            if name == "primary" or q.get("limits", "quarter") == "quarter":
                log.info("%s: %s", name, ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in q.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
