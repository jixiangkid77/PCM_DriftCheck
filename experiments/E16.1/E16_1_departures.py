#!/usr/bin/env python3
"""E16.1: false reports and detection of the check of E17, with its limits, on arrays, converters, temperatures and
images that depart from those of the limits.

Run from the project root:

    python experiments/E16.1/E16_1_departures.py              (full run)
    python experiments/E16.1/E16_1_departures.py --smoke      (pipeline check, on the tiles of a smoke run of E17)
    python experiments/E16.1/E16_1_departures.py --resume results/E16.1/<runstamp>

Needs the run of E17 with its files in partial/. Outputs per run: results/E16.1/<runstamp>/{config.json, rates.csv,
detection.csv, primary.csv, records/*.npz}, logs/E16.1/E16.1_<runstamp>.log.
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
from E14_4_costly_faults import base_inputs, limits17, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E16_config import E16Config  # noqa: E402
import E16_nonideal as e16  # noqa: E402
from E17_config import RULES as RULES17, STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E16_1_config import CONDITIONS, E17_RUN, IMAGES, MAIN, PRIMARY, RULES, E161Config  # noqa: E402

EXP = "E16.1"
CASES = tuple(c[0] for c in CONDITIONS) + IMAGES
UI = [[r[0] for r in RULES17].index(r) for r in RULES]
HARM = [i for i, f in enumerate(FAULTS) if f.startswith("adc_") or f == "data_line_open"]
_D = None


class Chain(e16.Chain):
    """E16's array; a renewal also returns the mean square of every statistic per group."""

    def renew(self, *a, **k_):
        k = super().renew(*a, **k_)
        k["all"] = self.last.copy()
        return k


def changed(D, kind, idx, seed):
    """Normalized images idx after the change."""
    x = D.T["x"][idx].astype(np.float32)
    if kind in ("dim", "bright"):
        x = np.clip(x * np.float32(0.7 if kind == "dim" else 1.3), 0.0, 255.0)
    if kind == "noisy":
        z = np.stack([np.random.default_rng(np.random.SeedSequence([seed, 8, int(i)])).standard_normal(x.shape[1:]) for i in idx])
        x = np.clip(x + 25.0 * z.astype(np.float32), 0.0, 255.0)
    return (((x / np.float32(255.0)) - D.R["mean"]) / D.R["std"]).astype(np.float32).transpose(0, 3, 1, 2)


def image_job(c, kind, use, e, e17c, e15):
    """Inputs of the tiles from chip c while the changed images run through it."""
    D = _D
    idx = D.images["use"][1]
    if kind == "repeat":
        idx = np.full(len(idx), idx[c])
    pos = e17.positions(D, use, (e.seed_base, 7, c), e15.eval_runs, len(idx))
    chip, out = e17.Chip(D, MODELS[D.e14.model], (e17c.seed_base, 9, 1, c)), {}
    for t in e.t:
        ti = e17c.t.index(t)
        chip.at(max(t / 2.0, 1.0), 1 + 2 * ti)
        gain = chip.gains("probe")
        chip.at(t, 2 + 2 * ti)
        tap = e17.Tap(D, use, pos)
        for i in range(0, len(idx), D.e14.batch):
            tap.i0, tap.n = i, len(idx[i:i + D.e14.batch])
            chip.forward(changed(D, kind, idx[i:i + D.e14.batch], e.seed_base), gain, tap)
        out.update({f"{t:g}_{b}": x for b, x in enumerate(tap.X)})
    return out


def tile_job(bi, b, e, e17c, e15, e14, run17, run_dir, lim):
    Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    Xd = np.load(run17 / "partial" / "design.npz")[f"use{bi}"] / 255.0
    K, w, nw = Wb.shape[1] // e14.m, e15.window, e15.eval_runs[0] * e15.eval_runs[1] // e15.window
    L = [lim[r, b[0].split(".")[0]] for r in RULES]
    H = np.zeros((len(CASES), len(RULES), len(e.t), e.chips, nw, K), np.float32)
    F = np.zeros((len(CASES), len(RULES), len(e.t), e.chips, nw, len(FAULTS)), np.float32)
    seed17 = e17c.seed_base
    for c in range(e.chips):
        P = np.load(run17 / "partial" / f"use_{c}.npz")
        for ci, case in enumerate(CASES):
            cond, j = dict(CONDITIONS[ci][1] if ci < len(CONDITIONS) else CONDITIONS[0][1]), min(ci, len(CONDITIONS)) % len(CONDITIONS)
            Z = np.load(run_dir / "partial" / f"{case}_{c}.npz") if case in IMAGES else None
            A = Chain(Wb, Xd, cond, e15, e14, E9Config(), E16Config(), np.random.SeedSequence([seed17, 1, 1, bi, c]), np.random.SeedSequence([e.seed_base, 1, bi, c, j]))
            fp = e142m.sites(bi, c, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=seed17), dataclasses.replace(E142Config(), seed_base=seed17))
            k0 = None
            for ti, t in enumerate(e.t):
                i17 = e17c.t.index(t)
                A.base = A.rng = np.random.default_rng(np.random.SeedSequence([seed17, 2, 1, bi, c, i17]))     # E17's read states
                Xs = P[f"store_{i17}_{bi}"] / 255.0
                X = (P[f"use_{i17}_{bi}"] if Z is None else Z[f"{t:g}_{bi}"]) / 255.0
                Xl, Xt = Xs[:e15.n_learn], Xs[e15.n_learn:]
                k = A.renew(max(t / 2.0, 1.0), Xl, Xt)
                k0 = k0 or k
                S, k = A.use(t, Xl, Xt, k)
                cs, s, cd, ck, z = A.healthy(X, S, False)
                fc, fs = A.faulty(X, S, False, z, cd, ck, fp)
                h, f = A.statistics(X, cs, s, k, slice(None)), A.statistics(X, fc, fs, k, slice(fp["g"], fp["g"] + 1))
                q = e17.spreads(k, k0)
                for r, ui in enumerate(UI):
                    oi = e17.OI[ui]
                    for u, div, dst in ((h[oi], q[ui], H), (f[oi], q[ui, fp["g"]], F)):
                        a, m = e15m.window_mr(u / div, w)
                        dst[ci, r, ti, c] = np.maximum(a / L[r][0], np.sqrt(m / L[r][1]))
                A.cool()
    return {"healthy": H, "faulty": F}


def worker(arg):
    kind, i, b, e, e17c, e15, e14, run17, run_dir, lim = arg
    out = Path(run_dir) / ("records" if kind == "tile" else "partial") / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = tile_job(i, b, e, e17c, e15, e14, Path(run17), Path(run_dir), lim) if kind == "tile" else image_job(i, kind, b, e, e17c, e15)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


def tables(run_dir, e, blocks, tiles, checks):
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in range(len(blocks))]
    su, layer = np.array([b[0].split(".")[0] for b in blocks]), [b[0] for b in blocks]
    stages = [s for s in STAGES if s in set(su)]
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    tw, ck = np.array([tiles[n] / layer.count(n) for n in layer]), np.array([checks[s] for s in stages], float)
    rows_r, rows_d, V = [], [], {}
    for ci, r, ti in np.ndindex(len(CASES), len(RULES), len(e.t)):
        base = {"condition": CASES[ci], "rule": RULES[r], "t_rel": e.t[ti]}
        v = np.array([(z["healthy"][ci, r, ti] > 1.0).mean() for z in R])
        st = np.stack([(W * v)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1)
        V[CASES[ci], RULES[r], ti] = st @ (ck / ck.sum())
        for part, x in [(s, st[:, i]) for i, s in enumerate(stages)] + [("network", V[CASES[ci], RULES[r], ti])]:
            est, lo, hi = e17.interval(x, e.level)
            rows_r.append({**base, "part": part, "windows_reported": est, "lo": lo, "hi": hi, "largest_tile": float(v[su == part].max() if part in stages else v.max())})
        D = np.stack([(z["faulty"][ci, r, ti] > 1.0).mean(axis=(0, 1)) for z in R])
        for name, x in [(f, D[:, i]) for i, f in enumerate(FAULTS)] + [("nine", D[:, HARM].mean(axis=1))]:
            est, lo, hi = e17.interval((W @ (tw * x)) / (W @ tw), e.level)
            rows_d.append({**base, "fault": name, "tiles": est, "lo": lo, "hi": hi})
    tp, prim = e.t.index(e.t_primary), []
    claims = [(f"P{i + 1}", f"windows of healthy groups reported over the network, {MAIN}, {c} minus base, t/t0 = {e.t_primary:g}",
               V[c, MAIN, tp] - V["base", MAIN, tp]) for i, c in enumerate(PRIMARY)]
    p = [e17.p_value(v) for _, _, v in claims]
    for (pid, what, v), a, b in zip(claims, p, net14.holm(p)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("rates", rows_r), ("detection", rows_d), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_r, rows_d, prim


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/")
    ap.add_argument("--out", default="results/E16.1")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17 = E161Config(), (ROOT / args.e17).resolve()
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261249, t=(1.0, 1e4), chips=1, n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E16.1/E16_1_departures.py", "E16.1/E16_1_config.py", "E16.1/E16_1_protocol.md", "E16.1/independent/e161_check.py",
                                        "E16/E16_nonideal.py", "E16/E16_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py")) + [run17 / "limits.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E16.1: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e16_1": dataclasses.asdict(e), "e17_run": run17.name, "conditions": CONDITIONS, "images": IMAGES, "rules": RULES, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CASES)} conditions, {len(RULES)} rules, {len(e.t)} ages")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use, lim = J["blocks"]["use"], limits17(run17, RULES, "stage")
    _D = e17.Design(e17c, e14, e15)
    pooled([(k, c, use, e, e17c, e15, e14, str(run17), str(run_dir), None) for c in range(e.chips) for k in IMAGES], e, log, t0, worker)
    pooled([("tile", i, b, e, e17c, e15, e14, str(run17), str(run_dir), lim) for i, b in enumerate(use)], e, log, t0, worker)
    rows_r, rows_d, prim = tables(run_dir, e, use, J["tiles"], J["checks"])
    again, old = tile_job(0, use[0], e, e17c, e15, e14, run17, run_dir, lim), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    d17 = [np.load(run17 / "records" / f"ev_{b}.npz") for b in range(len(use))]                                   # condition base against E17
    a17, u17, bad = [x[0] for x in e17.ARMS].index(e17.MAIN_ARM), [r[0] for r in RULES17].index(MAIN), 0
    for b, z in enumerate(d17):
        l_ = lim[MAIN, use[b][0].split(".")[0]]
        for ti, t in enumerate(e.t):
            s = z["healthy"][a17, u17, e17c.t.index(t), :e.chips].astype(np.float64)
            v = np.maximum(s[..., 0] / l_[0], np.sqrt(s[..., 1] / l_[1]))
            bad += int((np.abs(v - np.load(run_dir / "records" / f"tile_{b}.npz")["healthy"][0, RULES.index(MAIN), ti]) > 2e-3 * np.maximum(v, 1e-2)).sum())
    log.info("R0: window values of %s under base that differ from E17's records by more than their rounding: %d", MAIN, bad)
    for r in rows_r:
        if r["part"] == "network" and r["rule"] == MAIN and r["t_rel"] == e.t_primary:
            nine = next(x for x in rows_d if x["condition"] == r["condition"] and x["rule"] == MAIN and x["t_rel"] == e.t_primary and x["fault"] == "nine")
            log.info("%s: windows of healthy groups reported %.4f (%.4f to %.4f), nine faults %.3f", r["condition"], r["windows_reported"], r["lo"], r["hi"], nine["tiles"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
