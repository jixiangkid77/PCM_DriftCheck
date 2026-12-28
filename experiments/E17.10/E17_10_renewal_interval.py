#!/usr/bin/env python3
"""E17.10: false reports, detection and accuracy of the network when the band is renewed at every doubling of the age, or less often.

Run from the project root:

    python experiments/E17.10/E17_10_renewal_interval.py              (full run)
    python experiments/E17.10/E17_10_renewal_interval.py --smoke      (pipeline check: one chip, two intervals, 100 replicates)
    python experiments/E17.10/E17_10_renewal_interval.py --resume results/E17.10/<runstamp>

Needs the runs of E17 (partial/, records/), E17.2 and E17.6 (records/). Outputs per run: results/E17.10/<runstamp>/{config.json, rates.csv,
detection.csv, nine.csv, accuracy.csv, primary.csv, partial/{pred_*,codes_8}.npz, records/tile_*.npz}, logs/E17.10/E17.10_<runstamp>.log.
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
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E17_10_config import E172_RUN, E176_RUN, E17_RUN, INTERVALS, MAIN, SHARES, WIDTHS, E1710Config  # noqa: E402

EXP, O, E2 = "E17.10", band.OFFSETS.index("p1"), E172Config()
AI, UI = [x[0] for x in ARMS].index(MAIN_ARM), e17.NAMES.index("p1_shrunk")
_LAW = None


def renewed(t, r):
    """Age of the last renewal when an age t is in use."""
    return max(t / r, 1.0) if r else 1.0


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def chip_job(c, blocks, e, intervals, e17c, e15):
    """E17.2's chip: inputs of the tiles at the last renewal and in use, with the factors of the layers from that renewal, and the predictions."""
    D = band._D
    store, use = D.images["use"]
    ps = e17.positions(D, blocks, (E2.seed_base, 4, c), (e15.n_learn + e15.n_test, 1), len(store))
    pu = e17.positions(D, blocks, (E2.seed_base, 7, c), e15.eval_runs, len(use))
    chip, out = e17.Chip(D, MODELS[D.e14.model], (e17c.seed_base, 9, 1, c)), {}
    for ti, t in enumerate(e.t):
        role = 1 + 2 * E2.t.index(t)
        for r in intervals:
            chip.at(renewed(t, r), role)
            gain = chip.gains("probe")
            X, _ = e17.run_images(D, store, blocks, ps, chip, gain)
            out.update({f"store_{ti}_{r}_{i}": x for i, x in enumerate(X)})
            chip.at(t, role + 1)
            X, out[f"pred_{ti}_{r}"] = e17.run_images(D, use, blocks, pu, chip, gain)
            out.update({f"use_{ti}_{r}_{i}": x for i, x in enumerate(X)})
    return out


class Law(band.Law):
    """E17.2's law; the spread between the probe at the last renewal and a read in another state at the age t for any interval."""

    def __init__(self, Wb, p, q, laws, ages, draws, e14, e15, e9, seq):
        super().__init__(Wb, p, q, laws, ages[:1], 1, e14, e15, e9, seq)
        self.all, m, lam, dev, C = {}, e14.m, e14.c / e14.m, MODELS[e14.model], Wb.shape[1]
        self.ages, self.arrays = ages, []
        for d in range(draws):
            rd, rr = [np.random.default_rng(s) for s in np.random.SeedSequence([*seq, d]).spawn(2)]
            self.arrays.append((net14.program_block(Wb, dev, e14.g_min, m, e14.c, rd, e9.g_ref), rr.bit_generator.state))
        self.lam, self.m, self.C, self.dev = lam, m, C, dev

    def since(self, t, t0):
        """Mean square of the difference of two reads of the probe, at t and at t0. The draws are those of E17.2 for the age t."""
        if (t, t0) not in self.all:
            v = []
            for a, state in self.arrays:
                rr = np.random.default_rng()
                rr.bit_generator.state = state
                for _ in range(2 * self.ages.index(t)):                       # the draws of the ages before
                    rr.standard_normal((2,) + a["gp"].shape)
                y = []
                for age in (t, t0):
                    gp, gn, n = self.dev.drifted(a["gp"], a["nup"], age), self.dev.drifted(a["gn"], a["nun"], age), rr.standard_normal((2,) + a["gp"].shape)
                    z = self.p @ (self.dev.read(a["gp"], gp, age, n[0]) - self.dev.read(a["gn"], gn, age, n[1]))
                    y.append(z[self.C:] - self.lam * z[:self.C].reshape(-1, self.m).sum(axis=1))
                v.append(((y[0] - y[1]) ** 2).mean())
            self.all[t, t0] = float(np.mean(v))
        return self.all[t, t0]

    def mean_square(self, X, t, t0):
        self.d2 = np.full(len(self.ages), self.since(t, t0))
        return self.variance(X, self.ages.index(t), True)


def array_job(bi, blocks, e, intervals, e17c, e15, e14, run17, runs, run_dir):
    """Window statistics with the centre of the last renewal over the width measured at t0, the mean squares of the test inferences, and the factor
    of the law."""
    Wb, Xd = band.tile(bi, blocks, run17, e15, e14)
    K, w, nw, shape = Wb.shape[1] // e14.m, e15.window, math.prod(e15.eval_runs) // e15.window, (len(intervals), len(e.t), e.chips)
    H, F = np.zeros(shape + (nw, K, 2), np.float32), np.zeros(shape + (nw, len(FAULTS), 2), np.float32)
    ms, ms0, rho, group, law = np.zeros(shape + (K,)), np.zeros((e.chips, K)), np.zeros(shape), np.zeros(e.chips, np.int32), None
    for d in range(e.chips):
        c = e.first_chip + d
        old = np.load(runs["E17.2" if c < 16 else "E17.6"] / "records" / f"tile_{bi}.npz")
        first = np.load(runs["E17.2" if c < 16 else "E17.6"] / "partial" / f"chip_{c}.npz")[f"store_0_{bi}"] / 255.0
        P, A = np.load(run_dir / "partial" / f"chip_{c}.npz"), e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e17c.seed_base, 1, 1, bi, c]))
        law = law or Law(Wb.astype(np.float64), A.p, A.q, _LAW, E2.t, E2.law_draws, e14, e15, E9Config(), (E2.seed_base, 5, bi))
        fp = e142m.sites(bi, c, A.R, K, A.m, dataclasses.replace(E151Config(), seed_base=e17c.seed_base), dataclasses.replace(E142Config(), seed_base=e17c.seed_base))
        group[d], ms0[d] = fp["g"], old["ms"][O, 0, (c - 8) % 8]
        s0, v0 = band.shrunk(ms0[d]), law.mean_square(first, 1.0, 1.0)
        for ti, t in enumerate(e.t):
            for ri, r in enumerate(intervals):
                A.rng = np.random.default_rng(np.random.SeedSequence([e17c.seed_base, 2, 1, bi, c, e17c.t.index(t)]))
                Xs, X = P[f"store_{ti}_{r}_{bi}"] / 255.0, P[f"use_{ti}_{r}_{bi}"] / 255.0
                k = e17.renewal(A, renewed(t, r), Xs[:e15.n_learn], Xs[e15.n_learn:], E2.corr)
                S, ms[ri, ti, d] = A.read(t), k["all"][band.OI[O]]
                rho[ri, ti, d] = math.sqrt(law.mean_square(Xs, t, renewed(t, r)) / v0)
                cs, s, cd, ck, _ = A.healthy(X, S, False)
                H[ri, ti, d] = e17.three(A.statistics(X, cs, s, k, slice(None))[band.OI[O]] / s0, w)[..., :2]
                for fi, f in enumerate(FAULTS):
                    X_, cg, sg = A.group(X, S, f, fp, cd, ck, None)
                    F[ri, ti, d, :, fi] = e17.three(A.statistics(X_, cg, sg, k, slice(fp["g"], fp["g"] + 1))[band.OI[O]] / s0[fp["g"]], w)[:, 0, :2]
    return {"healthy": H, "faulty": F, "ms": ms, "ms0": ms0, "rho": rho, "group": group}


def worker(arg):
    kind, i, *rest, run_dir = arg
    out = run_dir / ("partial" if kind == "chip" else "records") / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    blocks, e, intervals, e17c, e15, e14, run17, runs = rest
    rec = chip_job(i, blocks, e, intervals, e17c, e15) if kind == "chip" else array_job(i, blocks, e, intervals, e17c, e15, e14, run17, runs, run_dir)
    if kind == "chip":
        np.savez_compressed(out.with_name(f"pred_{i}.npz"), **{k: v for k, v in rec.items() if k.startswith("pred")})
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def width_of(width, ms, ms0, rho):
    return np.ones(ms.shape) if width == "t0" else e177.inverse(width, ms, ms0, rho)


def scaled(x, q):
    """Running sum and sum of squares over another width; q: width of t0 over the width in use, with the axes of x but the last."""
    return x * np.stack([q, q * q], axis=-1).astype(np.float32)


def evaluate(T, limits, H, F, e, put, key, V, single=None, levels=None):
    """Rates of the healthy windows with every pair of limits, the faults with them, and with one factor per stage at a given share of the healthy
    windows (levels; 1 %). H, F: per tile chips x windows x groups (faults) x 2; limits: name -> replicates x tiles x 3; single: limits for the rates
    only."""
    pad = lambda x: np.concatenate([x, x[..., :1]], axis=-1)  # noqa: E731
    main, levels = next(iter(limits.values())), levels or {"matched": e.alpha_window}
    for name, L in {**limits, **(single or {})}.items():
        st = T.by_stage(T.shares([pad(h) for h in H], L))
        V[(*key.values(), name, "rate")] = st @ T.stage_w
        for part, v in [(s, st[:, i]) for i, s in enumerate(T.stages)] + [("network", st @ T.stage_w)]:
            put("rates", {**key, "limits": name, "part": part}, v, "windows_reported")
    fac = {name: np.empty((len(T.Wu), len(T.su))) for name in levels}
    for s in T.stages:
        ids = np.nonzero(T.su == s)[0]
        v = [T.level(H[b], main[0, b]).ravel() for b in ids]
        own = np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)])
        for name, a in levels.items():
            fac[name][:, ids] = e17.weighted_quantile(np.concatenate(v), own, T.Wu, 1.0 - a)[:, None]
    for name in (*limits, *levels):
        D = {}
        for fi, f in enumerate(FAULTS):
            X = [x[..., fi, :] for x in F]
            sh = np.stack([(T.level(x, main[0, b]).ravel()[None] > fac[name][:, [b]]).mean(axis=1) for b, x in enumerate(X)], axis=1) if name in levels else T.shares([pad(x) for x in X], limits[name])
            D[f] = T.average(sh, "tiles")
            put("detection", {**key, "limits": name, "fault": f}, D[f], "tiles")
        V[(*key.values(), name, "nine")] = np.mean([D[f] for f in e17.HARM], axis=0)
        put("nine", {**key, "limits": name}, V[(*key.values(), name, "nine")], "nine_tiles")


def claims_table(claims, e):
    p, prim = [e17.p_value(np.round(v, 9)) for _, v in claims], []
    for i, ((what, v), a, b) in enumerate(zip(claims, p, net14.holm(p))):
        m, lo, hi = e17.interval(v, e.level)
        prim.append({"id": f"P{i + 1}", "claim": what, "estimate": m, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    return prim


def tables(run_dir, run17, e, intervals, e17c, e15, J, log):
    use, rows, V, Ts = J["blocks"]["use"], {k: [] for k in ("rates", "detection", "nine", "accuracy")}, {}, {}
    for share, alpha in SHARES.items():
        T = Ts[share] = e17.Tables(run17, dataclasses.replace(e17c, n_boot=e.n_boot, alpha_pair=alpha), e15, {"dev": J["blocks"]["dev"], "use": use}, J["tiles"], J["checks"])
        T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    limits = {s: T.limits(AI, UI, "stage") for s, T in Ts.items()}
    only = lambda k: np.where(np.arange(3) == k, limits["full"], np.inf)  # noqa: E731
    single = {"full_running_sum": only(0), "full_squares": only(1)}            # which of the two sums reports
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in range(len(use))]
    put = lambda name, key, v, col: rows[name].append({**key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731
    for ri, r in enumerate(intervals):
        for width in WIDTHS:
            for ti, t in enumerate(e.t):
                q = [width_of(width, z["ms"][ri, ti], z["ms0"], z["rho"][ri, ti]) for z in R]
                H = [scaled(z["healthy"][ri, ti], np.broadcast_to(v[:, None], z["healthy"][ri, ti].shape[:-1])) for z, v in zip(R, q)]
                F = [scaled(z["faulty"][ri, ti], np.broadcast_to(v[np.arange(len(v)), z["group"]][:, None, None], z["faulty"][ri, ti].shape[:-1])) for z, v in zip(R, q)]
                evaluate(T, limits, H, F, e, put, {"interval": r, "width": width, "t_rel": t}, V, single)
        log.info("tables: interval %s", r or "none after t0")
    y = band._D.T["y"][band._D.images["use"][1]]
    for ti, t in enumerate(e.t):
        for r in intervals:
            v = np.array([(np.load(run_dir / "partial" / f"pred_{e.first_chip + d}.npz")[f"pred_{ti}_{r}"] == y).mean() for d in range(e.chips)])
            rows["accuracy"].append({"interval": r, "t_rel": t, "renewals_until_1e6": math.ceil(math.log(1e6) / math.log(r) - 1e-9) if r else 0, "accuracy": float(v.mean()), "lowest_chip": float(v.min()), "highest_chip": float(v.max())})
    tp, at = e.t_primary, f"{MAIN}, t/t0 = {e.t_primary:g}"
    G = lambda r, lim, what: V[r, MAIN, tp, lim, what]  # noqa: E731
    more = intervals[1:] if len(intervals) < 5 else (4, 10, 100, 0)
    claims = [(f"healthy windows reported over the network, limits of t0, interval {r or 'none after t0'} minus 2, {at}", G(r, "full", "rate") - G(2, "full", "rate")) for r in more]
    claims += [(f"nine faults at 1 % of the healthy windows, interval {r or 'none after t0'} minus 2, {at}", G(r, "matched", "nine") - G(2, "matched", "nine")) for r in more]
    rows["primary"] = claims_table(claims, e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def main() -> int:
    global _LAW
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.10")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, intervals, runs = E1710Config(), INTERVALS, {"E17.2": ROOT / E172_RUN, "E17.6": ROOT / E176_RUN}
    run17 = ROOT / E17_RUN
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e, intervals = dataclasses.replace(e, chips=1, t=(1e4,), n_boot=100), (2, 100)
    own = ("E17.10/E17_10_renewal_interval.py", "E17.10/E17_10_config.py", "E17.10/E17_10_protocol.md", "E17.10/independent/e1710_check.py", "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py", "E17.2/E17_2_band_width.py",
           "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [run17 / "limits.csv"] + [r / "config.json" for r in runs.values()])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.10: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_10": dataclasses.asdict(e), "runs": {"E17": run17.name, **{k: v.name for k, v in runs.items()}}, "intervals": intervals, "widths": WIDTHS, "shares": SHARES, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(intervals)} intervals, {len(e.t)} ages, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = [tuple(b) for b in J["blocks"]["use"]]
    band._D = e17.Design(e17c, e14, e15)
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(E2.t))
    _LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("network and law ready (%.0f s)", time.perf_counter() - t0)
    common = (use, e, intervals, e17c, e15, e14, run17, runs)
    pooled([("chip", e.first_chip + d, *common, run_dir) for d in range(e.chips)], e, log, t0, worker)
    pooled([("tile", b, *common, run_dir) for b in range(len(use))], e, log, t0, worker)
    ri, same, codes, law, diff = intervals.index(2), 0, [0, 0], 0.0, 0.0       # interval 2 is the renewal of E17.2 and E17.6
    for b in range(len(use)):
        x = np.load(run_dir / "records" / f"tile_{b}.npz")
        for d in range(e.chips):
            c = e.first_chip + d
            r = runs["E17.2" if c < 16 else "E17.6"]
            old, P, Q = np.load(r / "records" / f"tile_{b}.npz"), np.load(run_dir / "partial" / f"chip_{c}.npz"), np.load(r / "partial" / f"chip_{c}.npz")
            for ti, t in enumerate(e.t):
                i = E2.t.index(t)
                n = [int((P[f"{k}_{ti}_2_{b}"] != Q[f"{k}_{i}_{b}"]).sum()) for k in ("store", "use")]
                codes = [codes[0] + sum(n), codes[1] + P[f"store_{ti}_2_{b}"].size + P[f"use_{ti}_2_{b}"].size]
                law = max(law, abs(float(x["rho"][ri, ti, d] / old["rho"][O, 1, i, (c - 8) % 8]) - 1.0))
                if sum(n) == 0:
                    same += 1
                    diff = max(diff, float(np.abs(x["healthy"][ri, ti, d] - old["healthy"][O, i, (c - 8) % 8][..., :2]).max()), float(np.abs(x["faulty"][ri, ti, d] - old["faulty"][O, i, (c - 8) % 8][..., :2]).max()))
    log.info("R0: interval 2 against E17.2 and E17.6: %d of %d input codes differ; %d of %d records have the same inputs, their windows differ by at most %.1e; factor of the law by at most %.1e", *codes, same, len(use) * e.chips * len(e.t), diff, law)
    rows = tables(run_dir, run17, e, intervals, e17c, e15, J, log)
    again, old = array_job(0, *common, run_dir), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    first, tp = run_dir / "partial" / f"chip_{e.first_chip}.npz", e.t.index(e.t_primary)          # the input codes take 2.8 GB; those of one chip and age stay
    z = np.load(first)
    np.savez_compressed(run_dir / "partial" / f"codes_{e.first_chip}.npz", **{k_: z[k_] for k_ in z.files if k_.split("_")[1] == str(tp) and not k_.startswith("pred")})
    for p in (run_dir / "partial").glob("chip_*.npz"):
        p.unlink()
    for r in rows["rates"]:
        if r["part"] == "network":
            log.info("interval %s, %s, limits %s, t/t0 %g: healthy windows reported %.4f (%.4f to %.4f)", r["interval"], r["width"], r["limits"], r["t_rel"], r["windows_reported"], r["lo"], r["hi"])
    for r in rows["nine"]:
        log.info("interval %s, %s, limits %s, t/t0 %g: nine faults %.4f (%.4f to %.4f)", r["interval"], r["width"], r["limits"], r["t_rel"], r["nine_tiles"], r["lo"], r["hi"])
    for r in rows["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
