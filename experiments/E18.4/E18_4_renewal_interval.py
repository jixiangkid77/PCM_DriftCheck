#!/usr/bin/env python3
"""E18.4: false reports, detection and accuracy of the transformer when the band is renewed at every doubling of the age, or less often.

Run from the project root:

    python experiments/E18.4/E18_4_renewal_interval.py              (full run)
    python experiments/E18.4/E18_4_renewal_interval.py --smoke      (pipeline check: every seventh tile, one chip, one age, two intervals)
    python experiments/E18.4/E18_4_renewal_interval.py --resume results/E18.4/<runstamp>

Needs the run of E18 (partial/, records/), the weights in data/E18 and a C compiler. Outputs per run: results/E18.4/<runstamp>/{config.json,
rates.csv, detection.csv, nine.csv, accuracy.csv, primary.csv, records/chip_<chip>_<age>.npz}, logs/E18.4/E18.4_<runstamp>.log.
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
from E18_config import KINDS, E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E18_4_config import E17_RUN, E18_RUN, INTERVALS, SHARES, WIDTHS, E184Config  # noqa: E402

EXP, O, MAIN = "E18.4", e18.CENTRES.index("probe"), "law"
_D = _LAW = None


class Law(e1710.Law):
    """The variance law of E18 with the drift of the probe since a renewal of any age; the draws are those of E18."""

    def mean_square(self, X, t, t0):
        self.d2 = np.full(len(self.ages), self.since(t, t0))
        return e18.Law.variance(self, X, self.ages.index(t), O)


def job(arg):
    """Chip c at one age: inputs of the tiles and predictions with the factors of every last renewal, and on every tile the window statistics with the
    centre of that renewal over the width of t0, the mean squares of the test inferences and the factor of the law."""
    c, ti, picked, use, e, c18, intervals, e15, e14, run_dir = arg
    out = run_dir / "records" / f"chip_{c}_{ti}.npz"
    if out.exists():
        return out.stem, 0.0
    t0, D, t = time.perf_counter(), _D, e.t[ti]
    i, blocks = c18.t.index(t), [use[b] for b in picked]
    store, images = D.images["use_store"], D.images["use"]
    ps, pu = (e18.positions(D, use, (k, 1, c), plan, n) for k, plan, n in ((4, (e15.n_learn + e15.n_test, 1), len(store)), (7, e15.eval_runs, len(images))))
    chip, X, pred = e18.Chip(D, MODELS[c18.model], (c18.seed_base, 9, 1, c)), {}, []
    for r in intervals:
        chip.at(e1710.renewed(t, r), 1 + 2 * i)
        gain = chip.gains("probe")
        s = e18.run_images(D, store, blocks, [ps[b] for b in picked], chip, gain)[0]
        chip.at(t, 2 + 2 * i)
        u, p = e18.run_images(D, images, blocks, [pu[b] for b in picked], chip, gain)
        X[r] = s, u
        pred.append(p)
    w, K, nw, n = e15.window, blocks[0][3] // e14.m, math.prod(e15.eval_runs) // e15.window, (len(intervals), len(picked))
    H, F, ms, ms0, rho, group = np.zeros((*n, nw, K, 2), np.float32), np.zeros((*n, nw, len(FAULTS), 2), np.float32), np.zeros((*n, K)), np.zeros((len(picked), K)), np.ones(n), np.zeros(len(picked), np.int32)
    seeds, first = [dataclasses.replace(k(), seed_base=c18.seed_base) for k in (E151Config, E142Config)], np.load(ROOT / E18_RUN / "partial" / f"use_{c}.npz")
    for j, (bi, b) in enumerate(zip(picked, blocks)):
        A = e18.Array(chip, b, e15, e14, E9Config(), np.random.SeedSequence([c18.seed_base, 8, 1, bi, c, 0]))
        law = Law(D.V[b[0]][A.at], A.p, A.q, _LAW, c18.t, c18.law_draws, e14, e15, E9Config(), (c18.seed_base, 5, bi))
        fp, ms0[j] = e142m.sites(bi, c, A.R, K, A.m, *seeds), np.load(ROOT / E18_RUN / "records" / f"use_{bi}.npz")["ms"][O, 0, c]
        s0, v0, group[j] = band.shrunk(ms0[j]), law.mean_square(first[f"store_0_{bi}"] / 127.0, 1.0, 1.0), fp["g"]
        for ri, r in enumerate(intervals):
            Xs, Xu = (x[j] / 127.0 for x in X[r])
            A.rng = np.random.default_rng(np.random.SeedSequence([c18.seed_base, 8, 1, bi, c, 1 + i]))
            A.state(1 + 2 * i)
            k = A.renew_timed(e1710.renewed(t, r), None, Xs[e15.n_learn:], c18.corr)
            A.state(2 + 2 * i)
            S, ms[ri, j], rho[ri, j] = A.read(t), k["all"][O], math.sqrt(law.mean_square(Xs, t, e1710.renewed(t, r)) / v0)
            y, s, cd, ck, _ = A.healthy(Xu, S, False)
            H[ri, j] = e17.three(A.statistics(Xu, y, s, k, slice(None))[O] / s0, w)[..., :2]
            for fi, f in enumerate(FAULTS):
                X_, yg, sg = A.group(Xu, S, f, fp, cd, ck, None)
                F[ri, j, :, fi] = e17.three(A.statistics(X_, yg, sg, k, slice(fp["g"], fp["g"] + 1))[O] / s0[fp["g"]], w)[:, 0, :2]
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, healthy=H, faulty=F, ms=ms, ms0=ms0, rho=rho, group=group, pred=np.stack(pred), right=(np.stack(pred) == D.y[images]).sum(axis=1), images=len(images))
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


class Tables(e17.Tables):
    """Weights of the kinds of matrix and of the tiles as in E18, for the functions of E17."""

    def __init__(self, D, dev, use, e, e14):
        self.sd, self.su, layer = np.array([e18.kind_of(b[0]) for b in dev]), np.array([e18.kind_of(b[0]) for b in use]), [b[0] for b in use]
        self.stages = [k for k in KINDS if k in set(self.su)]
        self.Wd, self.Wu = e17.resamples(self.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(self.su, e.n_boot, [e.seed_base, 11, 1])
        self.tile_w = np.array([(D.M0[n].shape[0] // 128) * (D.M0[n].shape[1] // 128) / layer.count(n) for n in layer])
        self.stage_w = np.array([sum(math.ceil(D.M0[n].shape[0] / 128) * math.ceil(D.M0[n].shape[1] / e14.m) * D.hw[n][0] for n in D.M0 if n.startswith("blocks") and e18.kind_of(n) == k) for k in self.stages], float)
        self.stage_w /= self.stage_w.sum()
        self.N = [np.load(ROOT / E18_RUN / "records" / f"dev_{i}.npz")["healthy"] for i in range(len(dev))]

    def limits_at(self, share):
        """Limits per evaluated tile from the development tiles of its kind (replicates x tiles x 3); the third is not used."""
        L = np.full((len(self.Wd), len(self.su), 3), np.inf)
        for k in self.stages:
            L[:, self.su == k, :2] = e18.limits_of(self.N, self.sd, k, self.Wd, share)[:, None, O]
        return L


def tables(run_dir, D, dev, use, e, intervals, e14, log):
    T, rows, V = Tables(D, dev, use, e, e14), {k: [] for k in ("rates", "detection", "nine", "accuracy")}, {}
    limits = {n: T.limits_at(a) for n, a in SHARES.items()}
    only = lambda k: np.where(np.arange(3) == k, limits["full"], np.inf)  # noqa: E731
    single = {"full_running_sum": only(0), "full_squares": only(1)}
    put = lambda name, key, v, col: rows[name].append({**key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731
    for ti, t in enumerate(e.t):
        Z = [np.load(run_dir / "records" / f"chip_{c}_{ti}.npz") for c in range(e.chips)]
        R = {k: np.stack([z[k] for z in Z], axis=-1 if k == "right" else {"ms0": 1, "group": 1}.get(k, 2)) for k in ("healthy", "faulty", "ms", "ms0", "rho", "group", "right")}              # intervals x tiles x chips
        for ri, r in enumerate(intervals):
            for width in WIDTHS:
                H, F = [], []
                for b in range(len(use)):
                    q = e1710.width_of(width, R["ms"][ri, b], R["ms0"][b], R["rho"][ri, b])
                    h, f = R["healthy"][ri, b], R["faulty"][ri, b]
                    H.append(e1710.scaled(h, np.broadcast_to(q[:, None], h.shape[:-1])))
                    F.append(e1710.scaled(f, np.broadcast_to(q[np.arange(len(q)), R["group"][b]][:, None, None], f.shape[:-1])))
                e1710.evaluate(T, limits, H, F, e, put, {"interval": r, "width": width, "t_rel": t}, V, single)
            v = R["right"][ri] / int(Z[0]["images"])
            rows["accuracy"].append({"interval": r, "t_rel": t, "renewals_until_1e6": math.ceil(math.log(1e6) / math.log(r) - 1e-9) if r else 0, "accuracy": float(v.mean()), "lowest_chip": float(v.min()), "highest_chip": float(v.max())})
        log.info("tables: t/t0 = %g", t)
    tp, at = e.t_primary, f"{MAIN}, t/t0 = {e.t_primary:g}"
    G = lambda r, lim, what: V[r, MAIN, tp, lim, what]  # noqa: E731
    claims = [(f"healthy windows reported over the network, limits of t0, interval {r or 'none after t0'} minus 2, {at}", G(r, "full", "rate") - G(2, "full", "rate")) for r in intervals[1:]]
    claims += [(f"nine faults at 1 % of the healthy windows, interval {r or 'none after t0'} minus 2, {at}", G(r, "matched", "nine") - G(2, "matched", "nine")) for r in intervals[1:]]
    rows["primary"] = e1710.claims_table(claims, e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def main() -> int:
    global _D, _LAW
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E18.4")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, c18, intervals, (_, e15, e14) = E184Config(), E18Config(), INTERVALS, plan17(ROOT / E17_RUN)
    if args.smoke:
        e, intervals = dataclasses.replace(e, chips=1, t=(1e4,), n_boot=100), (2, 100)
    own = [f"E18.4/{n}" for n in ("E18_4_renewal_interval.py", "E18_4_config.py", "E18_4_protocol.md", "independent/e184_check.py")]
    h0 = net14.file_hashes(base_inputs((*own, "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E17.10/E17_10_renewal_interval.py", "E17.10/E17_10_config.py", "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py",
                                        "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")) + [ROOT / r / "config.json" for r in (E17_RUN, E18_RUN)]
                             + [ROOT / E18_RUN / "partial" / f"use_{c}.npz" for c in range(e.chips)] + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values() and not args.smoke:
        print("E18.4: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e18_4": dataclasses.asdict(e), "e18": dataclasses.asdict(c18), "runs": [E17_RUN, E18_RUN], "intervals": intervals, "widths": WIDTHS, "shares": SHARES, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(intervals)} intervals, {len(e.t)} ages, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    e18._LIB = e18.compiled()
    D = _D = e18._D = e18.Design(c18, e14, e15)
    dev, use = D.tiles()
    picked = list(range(0, len(use), 7 if args.smoke else 1))
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(c18.t))
    _LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("network and law ready: %d tiles (%.0f s)", len(picked), time.perf_counter() - t0)
    pooled([(c, ti, picked, use, e, c18, intervals, e15, e14, run_dir) for ti in range(len(e.t)) for c in range(e.chips)], e, log, t0, job)
    worst, same, ri = [0.0, 0.0], [0, 0], intervals.index(2)
    for ti, t in enumerate(e.t):                                              # interval 2 is the renewal of E18
        i = c18.t.index(t)
        for c in range(e.chips):
            z = np.load(run_dir / "records" / f"chip_{c}_{ti}.npz")
            same = [same[0] + int((z["pred"][ri] != np.load(ROOT / E18_RUN / "partial" / f"use_{c}.npz")[f"pred_{i}"]).sum()), same[1] + z["pred"].shape[1]]
            for j, b in enumerate(picked):
                old = np.load(ROOT / E18_RUN / "records" / f"use_{b}.npz")
                worst[0] = max(worst[0], float(np.abs(z["healthy"][ri, j] - old["healthy"][O, i, c]).max()), float(np.abs(z["faulty"][ri, j] - old["faulty"][O, i, c]).max()))
                worst[1] = max(worst[1], abs(float(z["rho"][ri, j] / old["rho"][O, i, c]) - 1.0))
    log.info("R0: interval 2 against E18: %d of %d classes differ; largest difference of a window %.1e, of a factor of the law %.1e", *same, *worst)
    rows = tables(run_dir, D, dev, [use[b] for b in picked], e, intervals, e14, log)
    f = run_dir / "records" / "chip_0_0.npz"
    old = dict(np.load(f))
    f.rename(f.with_name("first.npz"))
    job((0, 0, picked, use, e, c18, intervals, e15, e14, run_dir))
    log.info("R2: chip 0 at the first age computed again, every record equal: %s", all(np.array_equal(v, old[k]) for k, v in np.load(f).items()))
    f.with_name("first.npz").unlink()
    for r in rows["rates"]:
        if r["part"] == "network":
            log.info("interval %s, %s, limits %s, t/t0 %g: healthy windows reported %.4f (%.4f to %.4f)", r["interval"], r["width"], r["limits"], r["t_rel"], r["windows_reported"], r["lo"], r["hi"])
    for r in rows["nine"]:
        log.info("interval %s, %s, limits %s, t/t0 %g: nine faults %.4f (%.4f to %.4f)", r["interval"], r["width"], r["limits"], r["t_rel"], r["nine_tiles"], r["lo"], r["hi"])
    for r in rows["accuracy"]:
        log.info("interval %s, t/t0 %g: accuracy %.4f, chips %.4f to %.4f", r["interval"], r["t_rel"], r["accuracy"], r["lowest_chip"], r["highest_chip"])
    for r in rows["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
