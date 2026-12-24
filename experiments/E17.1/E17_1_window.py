#!/usr/bin/env python3
"""E17.1: what a window of 1000 inferences finds that ten windows of 100 do not, at the same share of healthy groups
reported, with the arrays, inputs, renewals and faults of E17.

Run from the project root:

    python experiments/E17.1/E17_1_window.py              (full run)
    python experiments/E17.1/E17_1_window.py --smoke      (pipeline check, on the tiles of a smoke run of E17)
    python experiments/E17.1/E17_1_window.py --resume results/E17.1/<runstamp>

Needs the run of E17 with its files in partial/. Outputs per run: results/E17.1/<runstamp>/{config.json, limits.csv,
rates.csv, detection.csv, primary.csv, records/*.npz}, logs/E17.1/E17.1_<runstamp>.log.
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
from E15_1_config import E151Config  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E17_config import RULES as RULES17, STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_1_config import DECISIONS, E17_RUN, LONG, MAIN, RULES, SHORT, E171Config  # noqa: E402

EXP = "E17.1"
CORR = {a[0]: a[2] for a in e17.ARMS}[e17.MAIN_ARM]
UI = [[r[0] for r in RULES17].index(r) for r in RULES]
FAULTS = e142m.FAULTS                                                         # the 34 classes that last
NINE = [i for i, f in enumerate(FAULTS) if f in e17.HARM]
_D = None


def sums(u):
    """Per 1000 inferences and column: (largest running sum, sum of squares) of the largest of the ten windows of 100
    in each of the two, and of the window of 1000."""
    a, b = e15m.window_mr(u, SHORT)
    n = LONG // SHORT
    c, d = e15m.window_mr(u, LONG)
    return np.stack([np.stack([x.reshape((-1, n) + x.shape[1:]).max(axis=1) for x in (a, b)], axis=-1), np.stack([c, d], axis=-1)], axis=-2)


def healthy(A, X, S, k, q):
    c, s, cd, ck, _ = A.healthy(X, S, False)
    u = A.statistics(X, c, s, k, slice(None))
    return np.stack([sums(u[e17.OI[ui]] / q[ui]) for ui in UI]), cd, ck


def dev_inputs(c, blocks, e, e17c, e15):
    """Inputs of the development tiles from E17's development chip c at t0, in runs of 1000 consecutive positions."""
    D = _D
    store, use = D.images["dev"]
    chip, out = e17.Chip(D, MODELS[D.e14.model], (e17c.seed_base, 9, 0, c)), {}
    chip.at(1.0, 1)
    gain = chip.gains("probe")
    for part, idx, role, plan, state in (("store", store, 4, (e15.n_learn + e15.n_test, 1), 1), ("use", use, 7, e15.eval_runs, 2)):
        chip.at(1.0, state)
        X, _ = e17.run_images(D, idx, blocks, e17.positions(D, blocks, (e.seed_base, role, c), plan, len(idx)), chip, gain)
        out.update({f"{part}_0_{i}": x for i, x in enumerate(X)})
    return out


def job(kind, bi, b, e, e17c, e15, e14, run17, run_dir):
    """Records of a development tile at t0 (healthy groups) or of an evaluation tile (healthy groups and faults)."""
    dev, part = kind == "cal", "dev" if kind == "cal" else "use"
    Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    Xd = np.load(run17 / "partial" / "design.npz")[f"{part}{bi}"] / 255.0
    ages, chips, seed = (1.0,) if dev else e.t, e17c.dev_chips if dev else e17c.chips, e.seed_base if dev else e17c.seed_base
    H, F = [], []
    for c in range(chips):
        P = np.load((run_dir if dev else run17) / "partial" / f"{part}_{c}.npz")
        A, k0 = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([seed, 1, int(not dev), bi, c])), None
        fp = e142m.sites(bi, c, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=seed), dataclasses.replace(E142Config(), seed_base=seed))
        for t in ages:
            ti = e17c.t.index(t)
            A.rng = np.random.default_rng(np.random.SeedSequence([seed, 2, int(not dev), bi, c, ti]))
            Xs, X = P[f"store_{ti}_{bi}"] / 255.0, P[f"use_{ti}_{bi}"] / 255.0
            k = e17.renewal(A, max(t / 2.0, 1.0), Xs[:e15.n_learn], Xs[e15.n_learn:], CORR)
            k0 = k0 or k
            q, S = e17.spreads(k, k0), A.read(t)
            h, cd, ck = healthy(A, X, S, k, q)
            H.append(h)
            for f in () if dev else FAULTS:
                X_, cs, s = A.group(X, S, f, fp, cd, ck, None)
                u = A.statistics(X_, cs, s, k, slice(fp["g"], fp["g"] + 1))
                F.append(np.stack([sums(u[e17.OI[ui]] / q[ui, fp["g"]])[:, 0] for ui in UI]))
    H = np.array(H, np.float32).reshape((chips, len(ages), len(RULES)) + H[0].shape[1:])
    if dev:
        return {"healthy": H}                                                 # chips x 1 x rules x blocks x K x (short, long) x 2
    return {"healthy": H, "faulty": np.array(F, np.float32).reshape((chips, len(ages), len(FAULTS), len(RULES)) + F[0].shape[1:])}


def worker(arg):
    kind, i, b, e, e17c, e15, e14, run17, run_dir = arg
    out = Path(run_dir) / ("partial" if kind == "dev" else "records") / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = dev_inputs(i, b, e, e17c, e15) if kind == "dev" else job(kind, i, b, e, e17c, e15, e14, Path(run17), Path(run_dir))
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


def tables(run_dir, e, blocks, tiles, checks):
    sd, su = (np.array([b[0].split(".")[0] for b in blocks[k]]) for k in ("dev", "use"))
    layer, stages = [b[0] for b in blocks["use"]], [s for s in STAGES if s in set(su)]
    C = [np.load(run_dir / "records" / f"cal_{b}.npz")["healthy"] for b in range(len(sd))]
    R = [dict(np.load(run_dir / "records" / f"ev_{b}.npz")) for b in range(len(su))]
    Wd, Wu = e17.resamples(sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(su, e.n_boot, [e.seed_base, 11, 1])
    tw, ck = np.array([tiles[n] / layer.count(n) for n in layer]), np.array([checks[s] for s in stages], float)
    lim, rows_l = {}, []
    for r in range(len(RULES)):
        for w, a in np.ndindex(2, 2):                                         # window, full or half share
            L = np.empty((e.n_boot + 1, len(su), 2))
            for s in stages:
                ids = np.nonzero(sd == s)[0]
                own = np.concatenate([np.full(C[i][:, 0, r, ..., w, 0].size, i) for i in ids])
                for j in range(2):
                    v = np.concatenate([C[i][:, 0, r, ..., w, j].ravel() for i in ids])
                    L[:, su == s, j] = e17.weighted_quantile(v, own, Wd, 1.0 - e.alpha / (2.0 * (1 + a)))[:, None]
                rows_l.append({"rule": RULES[r], "stage": s, "window": (SHORT, LONG)[w], "share": e.alpha / (1 + a),
                               "running_sum": L[0, su == s][0, 0], "sum_of_squares": L[0, su == s][0, 1]})
            lim[r, w, a] = L

    def shares(x, r):
        """Per replicate the share of 1000 inferences reported by each decision. x: values (... x 2 windows x 2) per tile."""
        out = np.empty((len(DECISIONS), e.n_boot + 1, len(su)))
        for b, v in enumerate(x):
            v = v.reshape(-1, 2, 2)
            hit = lambda w, a, rep: (v[:, w, 0] > lim[r, w, a][rep, b, 0]) | (v[:, w, 1] > lim[r, w, a][rep, b, 1])  # noqa: E731,B023
            seen = {}
            for rep in range(e.n_boot + 1):
                key = tuple(lim[r, w, a][rep, b, j] for w in range(2) for a in range(2) for j in range(2))
                if key not in seen:
                    seen[key] = (hit(0, 0, rep).mean(), hit(1, 0, rep).mean(), (hit(0, 1, rep) | hit(1, 1, rep)).mean())
                out[:, rep, b] = seen[key]
        return out

    rows_r, rows_d, V = [], [], {}
    for r, ti in np.ndindex(len(RULES), len(e.t)):
        base = {"rule": RULES[r], "t_rel": e.t[ti]}
        h = shares([z["healthy"][:, ti, r] for z in R], r)
        for d, name in enumerate(DECISIONS):
            st = np.stack([(Wu * h[d])[:, su == s].sum(axis=1) / Wu[:, su == s].sum(axis=1) for s in stages], axis=1)
            for p_, x in [(s, st[:, i]) for i, s in enumerate(stages)] + [("network", st @ (ck / ck.sum()))]:
                est, lo, hi = e17.interval(x, e.level)
                rows_r.append({**base, "decision": name, "part": p_, "groups_reported": est, "lo": lo, "hi": hi})
        nine = 0.0
        for fi, f in list(enumerate(FAULTS)) + [(None, "nine")]:
            g = nine / len(NINE) if fi is None else shares([z["faulty"][:, ti, fi, r] for z in R], r)
            if fi in NINE:
                nine = nine + g
            for d, name in enumerate(DECISIONS):
                x = (Wu * g[d]) @ tw / (Wu @ tw)
                V[r, ti, f, name] = x
                est, lo, hi = e17.interval(x, e.level)
                rows_d.append({**base, "decision": name, "fault": f, "tiles": est, "lo": lo, "hi": hi})
    m, tp, at = RULES.index(MAIN), e.t.index(e.t_primary), f"{MAIN}, t/t0 = {e.t_primary:g}"
    claims = [(f"P{i + 1}", f"{f} reported within {LONG} inferences, {a} minus short, {at}", V[m, tp, f, a] - V[m, tp, f, "short"])
              for i, (f, a) in enumerate((("data_line_open", "long"), ("adc_5_1", "long"), ("nine", "long"), ("nine", "both")))]
    p, prim = [e17.p_value(v) for _, _, v in claims], []
    for (pid, what, v), a, b in zip(claims, p, net14.holm(p)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("limits", rows_l), ("rates", rows_r), ("detection", rows_d), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_r, rows_d, prim


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/")
    ap.add_argument("--out", default="results/E17.1")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17 = E171Config(), (ROOT / args.e17).resolve()
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e = dataclasses.replace(e, t=(1.0, 1e4), n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E17.1/E17_1_window.py", "E17.1/E17_1_config.py", "E17.1/E17_1_protocol.md", "E17.1/independent/e171_check.py",
                                        "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py")) + [run17 / "config.json"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.1: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_1": dataclasses.asdict(e), "e17_run": run17.name, "rules": RULES, "decisions": DECISIONS, "windows": (SHORT, LONG), "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(RULES)} rules, {len(DECISIONS)} decisions, {len(FAULTS)} faults, {len(e.t)} ages")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    blocks, _D = J["blocks"], e17.Design(e17c, e14, e15)
    rest = (e, e17c, e15, e14, str(run17), str(run_dir))
    pooled([("dev", c, blocks["dev"], *rest) for c in range(e17c.dev_chips)], e, log, t0, worker)
    pooled([("cal", i, b, *rest) for i, b in enumerate(blocks["dev"])] + [("ev", i, b, *rest) for i, b in enumerate(blocks["use"])], e, log, t0, worker)
    rows_r, rows_d, prim = tables(run_dir, e, blocks, J["tiles"], J["checks"])
    again, old = job("ev", 0, blocks["use"][0], e, e17c, e15, e14, run17, run_dir), np.load(run_dir / "records" / "ev_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in rows_r:
        if r["part"] == "network" and r["rule"] == MAIN:
            log.info("%s, %s, t/t0 %g: healthy groups reported within %d inferences %.4f (%.4f to %.4f)", r["rule"], r["decision"], r["t_rel"], LONG, r["groups_reported"], r["lo"], r["hi"])
    for r in rows_d:
        if r["fault"] in ("nine", "data_line_open", "data_dead", "adc_5_1", "adc_4_1") and r["rule"] == MAIN and r["t_rel"] == e.t_primary:
            log.info("%s, %s: %.3f (%.3f to %.3f)", r["fault"], r["decision"], r["tiles"], r["lo"], r["hi"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
