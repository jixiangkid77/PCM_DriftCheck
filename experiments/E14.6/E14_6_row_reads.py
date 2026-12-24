#!/usr/bin/env python3
"""E14.6: which faults one read of every row finds at a renewal when it is compared with the stored weights.

Run from the project root:

    python experiments/E14.6/E14_6_row_reads.py              (full run)
    python experiments/E14.6/E14_6_row_reads.py --smoke      (pipeline check)
    python experiments/E14.6/E14_6_row_reads.py --resume results/E14.6/<runstamp>

Needs the run of E17 with its files in partial/. Outputs per run: results/E14.6/<runstamp>/{config.json, limits.csv,
healthy.csv, detection.csv, primary.csv, records/*.npz}, logs/E14.6/E14.6_<runstamp>.log.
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
from E14_5_renewals import inputs  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E17_config import STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E14_6_config import ARMS, CLAIMS, E17_RUN, FAULTS, SE_FLOOR, SETS, STATS, ZERO_READS, E146Config  # noqa: E402

EXP = "E14.6"
CASES = ("none",) + FAULTS
_D = None


class Array(e142m.Array):
    """E14.2's array with every bit of an input register, and noise in the conversions."""
    out_noise, gen = 0.0, None

    def outputs(self, X, S):
        f = self.fault
        if f is not None and f.startswith("dac_"):
            b, v = (int(x) for x in f.split("_")[1:])
            c = np.rint(255.0 * X[:, self.fp["i1"]]).astype(np.int64)
            X = X.copy()
            X[:, self.fp["i1"]] = (c | (1 << b) if v else c & ~(1 << b)) / 255.0
            self.fault = None
        y = super().outputs(X, S)
        self.fault = f
        return y + self.out_noise * self.q * self.gen.standard_normal(y.shape) if self.out_noise else y

    def measure(self, Xt, states, seed):
        """The probe, the test inferences and the reads of the rows at a renewal, with the present fault: rms error of every
        column in the test inferences, and the four values of the rows. states: read states of the three."""
        self.gen, C, T = np.random.default_rng(seed), self.C, self.T_
        cd, _ = self.convert(self.p[None], states[0], False, None)
        h = self.kappa0 / max(self.q * float(np.abs(cd).sum()), 1e-12)        # drift compensation of the renewal
        cd, ck = self.convert(Xt, states[1], False, None)
        e2 = ((h * np.concatenate([cd * self.q, ck * (self.q * self.stp)], axis=1) - Xt @ T) ** 2).mean(axis=0)
        cd, ck = self.convert(np.eye(self.R), states[2], False, None)
        c0, _ = self.convert(np.zeros((ZERO_READS, self.R)), states[2], False, None)
        D = h * np.concatenate([cd * self.q, ck * (self.q * self.stp)], axis=1) - T
        rms, zero = np.sqrt((D[:, :C] ** 2).mean()), np.abs(e142m.unit_rows(T[:, :C]) @ c0.mean(axis=0))
        return e2, [gains(D[:, :C], T[:, :C]).max(), np.abs(D).max() / rms, np.sqrt((D ** 2).mean(axis=0).max()) / rms, zero.max()]


def gains(D, T):
    """Deviation of the gain of every row from the median row's, over its standard error from the scatter of the row's own
    differences."""
    q = np.maximum((T ** 2).sum(axis=1), 1e-12)
    a = (D * T).sum(axis=1) / q
    se = np.sqrt((((D - a[:, None] * T) * T) ** 2).sum(axis=1)) / q
    return np.abs(a - np.median(a)) / np.maximum(se, SE_FLOOR)


def errors(e2, C):
    """rms error of a column, half its own mean square and half that of all columns of its kind (E14.5)."""
    return np.sqrt(0.5 * (e2 + np.r_[np.full(C, e2[:C].mean()), np.full(len(e2) - C, e2[C:].mean())]))


def array(kind, b, bi, part, d, e, e15, e14, run17):
    Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    A = Array(Wb, np.load(run17 / "partial" / "design.npz")[f"{part}{bi}"] / 255.0, MODELS[e14.model], e15, e14, E9Config(),
              np.random.SeedSequence([e.seed_base, 1, int(kind != "dev"), bi, d]))
    A.T_ = np.concatenate([Wb * (1.0 - A.g_min), A.U], axis=1)
    return A


def job(kind, tile, e, e17c, e15, e14, run17):
    """Healthy development arrays (draws x ages x values), or arrays with every fault (arms x ages x chips x cases x values)."""
    b, bi, part = tile
    n, dev = e.dev_draws if kind == "dev" else e.chips, kind == "dev"
    out = np.full((1 if dev else len(ARMS), len(e.t), n, 1 if dev else len(CASES), len(STATS)), np.nan, np.float32)
    Xs = [inputs(run17, "dev", c, bi, 1.0, e17c, e15.n_learn) for c in range(min(n, e17c.dev_chips))] if dev else None
    for d in range(n):
        A = array(kind, b, bi, part, d, e, e15, e14, run17)
        A.fp = e142m.sites(bi, d, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=e17c.seed_base),
                           dataclasses.replace(E142Config(), seed_base=e17c.seed_base))
        for ai in range(out.shape[0]):
            A.out_noise, ref = ARMS[ai][1], None
            for ti, t in enumerate(e.t):
                Xt = (Xs[d % len(Xs)] if dev else inputs(run17, part, d, bi, t, e17c, e15.n_learn))[1]
                key = [int(not dev), bi, d, ti]
                A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, *key]))
                states = [A.read(t) for _ in range(3)]
                for ci in range(out.shape[3]):
                    A.fault = None if CASES[ci] == "none" else CASES[ci]
                    e2, v = A.measure(Xt, states, np.random.SeedSequence([e.seed_base, 3, *key]))
                    if ref is None:                                           # the healthy array at t0
                        ref = errors(e2, A.C)
                    out[ai, ti, d, ci] = v + [np.nan if ti == 0 else np.max(np.sqrt(e2) / ref)]
    return {"stats": out}


def worker(arg):
    kind, i, tile, e, e17c, e15, e14, run17, run_dir = arg
    out = Path(run_dir) / "records" / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = job(kind, tile, e, e17c, e15, e14, Path(run17))
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


def limits(run_dir, e, stage):
    """stage -> limits (ages x values): row, cell and column share alpha, weights has it alone, zero is fixed."""
    out = {}
    for s in dict.fromkeys(stage):
        D = np.concatenate([np.load(run_dir / "records" / f"dev_{b}.npz")["stats"][0, :, :, 0] for b in np.nonzero(stage == s)[0]], axis=1).astype(np.float64)
        L = np.full((len(e.t), len(STATS)), np.inf)
        for ti, j in np.ndindex(*L.shape):
            if STATS[j] == "zero":
                L[ti, j] = e.zero_limit
            elif STATS[j] != "weights" or ti:
                L[ti, j] = np.quantile(D[ti, :, j], 1.0 - (e.alpha if STATS[j] == "weights" else e.alpha / 3.0), method="inverted_cdf")
        out[s] = L
    return out


def tables(run_dir, e, blocks, tiles, part):
    sd, su = (np.array([b[0].split(".")[0] for b in blocks[k]]) for k in ("dev", part))
    layer, lim, stages = [b[0] for b in blocks[part]], limits(run_dir, e, sd), [s for s in STAGES if s in set(su)]
    tw = np.array([tiles[n] / layer.count(n) for n in layer])
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    S = np.stack([np.load(run_dir / "records" / f"tile_{b}.npz")["stats"] for b in range(len(su))])        # tiles x arms x ages x chips x cases x values
    hit = np.nan_to_num(S, nan=-np.inf) > np.stack([lim[s] for s in su])[:, None, :, None, None]
    est = lambda x: e17.interval((W @ (tw * x)) / (W @ tw), e.level)  # noqa: E731
    rows_l = [{"stage": s, "t_rel": t, **{n: lim[s][ti, j] for j, n in enumerate(STATS)}} for s in lim for ti, t in enumerate(e.t)]
    rows_h, rows_d, V = [], [], {}
    for ci, ai, ti in np.ndindex(len(CASES), len(ARMS), len(e.t)):
        for name, vals in [*SETS.items(), *((v, (v,)) for v in SETS["rows"])]:
            if ti == 0 and name == "weights":
                continue
            x = hit[:, ai, ti, :, ci][..., [STATS.index(v) for v in vals]].any(axis=-1).mean(axis=1)
            v = est(x)
            V[CASES[ci], ARMS[ai][0], ti, name] = x
            r = {"converters": ARMS[ai][0], "t_rel": e.t[ti], "compared": name, "arrays": v[0], "lo": v[1], "hi": v[2], **{s: float(x[su == s].mean()) for s in stages}}
            if ci == 0:
                rows_h.append(r)
            else:
                rows_d.append({"fault": CASES[ci], **r})
    tp = e.t.index(e.t_primary)
    claims = [(f"{f}, rows minus weights", V[f, "ideal", tp, "rows"] - V[f, "ideal", tp, "weights"]) for f in CLAIMS]
    claims += [(f"arrays without a fault reported, rows, minus {e.alpha:g}", V["none", "ideal", tp, "rows"] - e.alpha),
               ("word_line_open, rows, noise_1 minus ideal", V["word_line_open", "noise_1", tp, "rows"] - V["word_line_open", "ideal", tp, "rows"])]
    v = [(W @ (tw * x)) / (W @ tw) for _, x in claims]
    p, prim = [e17.p_value(x) for x in v], []
    for i, ((what, _), x, a, b) in enumerate(zip(claims, v, p, net14.holm(p))):
        m, lo, hi = e17.interval(x, e.level)
        prim.append({"id": f"P{i + 1}", "claim": f"{what}, t/t0 = {e.t_primary:g}", "estimate": m, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("limits", rows_l), ("healthy", rows_h), ("detection", rows_d), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_h, rows_d, prim


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/")
    ap.add_argument("--out", default="results/E14.6")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17 = E146Config(), (ROOT / args.e17).resolve()
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261249, chips=2, dev_draws=16, n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E14.6/E14_6_row_reads.py", "E14.6/E14_6_config.py", "E14.6/E14_6_protocol.md", "E14.6/independent/e146_check.py",
                                        "E14.5/E14_5_renewals.py", "E14.5/E14_5_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py",
                                        "E16/E16_nonideal.py", "E16/E16_config.py")))
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E14.6: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_6": dataclasses.asdict(e), "e17_run": run17.name, "faults": FAULTS, "values": STATS, "compared": SETS, "converters": ARMS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(FAULTS)} faults, {len(e.t)} ages, {len(ARMS)} converter models, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J, part = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8")), "dev" if args.smoke else "use"
    step = 4 if args.smoke else 1
    blocks, ids = {k: v[::step] for k, v in J["blocks"].items()}, {k: list(range(0, len(v), step)) for k, v in J["blocks"].items()}
    (run_dir / "partial" / "blocks.json").write_text(json.dumps({"blocks": blocks, "tiles": J["tiles"], "part": part}), encoding="utf-8")
    _D = e17.Design(e17c, e14, e15)
    jobs = [("dev", i, (b, ids["dev"][i], "dev")) for i, b in enumerate(blocks["dev"])] + [("tile", i, (b, ids[part][i], part)) for i, b in enumerate(blocks[part])]
    pooled([(k, i, b, e, e17c, e15, e14, str(run17), str(run_dir)) for k, i, b in jobs], e, log, t0, worker)
    rows_h, rows_d, prim = tables(run_dir, e, blocks, J["tiles"], part)
    again = job("tile", (blocks[part][0], ids[part][0], part), e, e17c, e15, e14, run17)["stats"]
    log.info("R2: tile 0 computed again, every record equal: %s", np.array_equal(again, np.load(run_dir / "records" / "tile_0.npz")["stats"], equal_nan=True))
    for r in rows_h + [r for r in rows_d if r["converters"] == "ideal" and r["t_rel"] == e.t_primary]:
        if r["compared"] in SETS:
            log.info("%s, %s, t/t0 = %g, %s: %.3f (%.3f to %.3f)", r.get("fault", "no fault"), r["converters"], r["t_rel"], r["compared"], r["arrays"], r["lo"], r["hi"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
