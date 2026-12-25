#!/usr/bin/env python3
"""E16.3: the departures of E16.1 and E16.2 with the width of the band from the variance law in place of the measured one.

Run from the project root:

    python experiments/E16.3/E16_3_computed_width.py              (full run)
    python experiments/E16.3/E16_3_computed_width.py --smoke      (pipeline check, three tiles)
    python experiments/E16.3/E16_3_computed_width.py --resume results/E16.3/<runstamp>

Needs the runs of E16.1, E16.2, E17 and E17.2 with their records and input codes. Outputs per run: results/E16.3/<runstamp>/
{config.json, rates.csv, detection.csv, primary.csv, records/*.npz}, logs/E16.3/E16.3_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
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
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, limits17, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS, OFFSETS as ALL_OFFSETS  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E16_config import E16Config  # noqa: E402
import E16_1_departures as e161  # noqa: E402
import E16_1_config as c161  # noqa: E402
import E16_2_conversion as e162  # noqa: E402
import E16_2_config as c162  # noqa: E402
from E17_config import ARMS, MAIN_ARM, STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E16_3_config import CLAIMS, E161_RUN, E162_RUN, E172_RUN, E17_RUN, MAIN, OWN, WIDTHS, E163Config  # noqa: E402

EXP = "E16.3"
RULE = c161.MAIN                                                          # p1_shrunk
P1 = ALL_OFFSETS.index("p1")
# (run, position there, name, condition, changed images)
CASES = tuple(("E16.1", i, n, c, None) for i, (n, c) in enumerate(c161.CONDITIONS)) \
    + tuple(("E16.1", len(c161.CONDITIONS) + i, n, c161.CONDITIONS[0][1], n) for i, n in enumerate(c161.IMAGES)) \
    + tuple(("E16.2", i, n, c, None) for i, (n, c) in enumerate(c162.CONDITIONS))
HARM = [i for i, f in enumerate(FAULTS) if f.startswith("adc_") or f == "data_line_open"]
_D = _LAWS = None


def tile_job(bi, b, e, e161c, e162c, e17c, e15, e14, run17, run161, run172, lim, cases, windows):
    """Mean squares of the test inferences per case, age, chip and group at the last renewal (first: at the renewal of t0, before
    a change of temperature); widths of the law over that of t0; with windows also every window value of the run it belongs to."""
    Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    Xd = np.load(run17 / "partial" / "design.npz")[f"use{bi}"] / 255.0
    K, w, seed17, T = Wb.shape[1] // e14.m, e15.window, e17c.seed_base, e161c.t
    L, nw = lim[b[0].split(".")[0]], e15.eval_runs[0] * e15.eval_runs[1] // e15.window
    ms, ms0 = np.zeros((len(cases), len(T), e161c.chips, K)), np.zeros((len(cases), e161c.chips, K))
    out = {"ms": ms, "first": ms0}
    if windows:
        out |= {"healthy": np.zeros((len(cases), len(T), e161c.chips, nw, K), np.float32), "faulty": np.zeros((len(cases), len(T), e161c.chips, nw, len(FAULTS)), np.float32)}
    group = np.zeros(e161c.chips, np.int32)
    for c in range(e161c.chips):
        P = np.load(run17 / "partial" / f"use_{c}.npz")
        for ci, (run, j, _, cond, image) in enumerate(cases):
            Z = np.load(run161 / "partial" / f"{image}_{c}.npz") if image else None
            first, cond = run == "E16.1", dict(cond)
            ec = dataclasses.replace(e15, adc_bits_ck=cond.get("ck_bits", e15.adc_bits_ck))
            seq = np.random.SeedSequence([(e161c if first else e162c).seed_base, 1, bi, c, 0 if image else j])
            A = (e161 if first else e162).Chain(Wb, Xd, cond, ec, e14, E9Config(), E16Config(), np.random.SeedSequence([seed17, 1, 1, bi, c]), seq)
            fp = e142m.sites(bi, c, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=seed17), dataclasses.replace(E142Config(), seed_base=seed17))
            group[c] = fp["g"]
            for ti, t in enumerate(T):
                i17 = e17c.t.index(t)
                A.base = A.rng = np.random.default_rng(np.random.SeedSequence([seed17, 2, 1, bi, c, i17]))
                Xs = P[f"store_{i17}_{bi}"] / 255.0
                X = (P[f"use_{i17}_{bi}"] if Z is None else Z[f"{t:g}_{bi}"]) / 255.0
                Xl, Xt = Xs[:e15.n_learn], Xs[e15.n_learn:]
                k = A.renew(max(t / 2.0, 1.0), Xl, Xt)
                if ti == 0:
                    ms0[ci, c] = k["all"][P1]
                S, k = A.use(t, Xl, Xt, k)
                ms[ci, ti, c] = k["all"][P1]
                if windows or cond.get("out_noise") or cond.get("noise_white"):      # their draws come from the same stream
                    cs, s, cd, ck, z = A.healthy(X, S, False)
                    fc, fs = A.faulty(X, S, False, z, cd, ck, fp)
                if windows:
                    q = band.shrunk(k["all"][P1])
                    for u, div, dst in ((A.statistics(X, cs, s, k, slice(None))[P1], q, "healthy"), (A.statistics(X, fc, fs, k, slice(fp["g"], fp["g"] + 1))[P1], q[fp["g"]], "faulty")):
                        a, m = e15m.window_mr(u / div, w)
                        out[dst][ci, ti, c] = np.maximum(a / L[0], np.sqrt(m / L[1]))
                A.cool()
    out["group"] = group
    own = np.ones((len(OWN), len(T), e161c.chips))
    A = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([seed17, 1, 1, bi, 0]))
    for mi, model in enumerate(OWN):
        law = band.Law(Wb.astype(np.float64), A.p, A.q, _LAWS[model], T, e.law_draws, dataclasses.replace(e14, model=model), e15, E9Config(), (e.seed_base, 5, bi, mi))
        for c in range(e161c.chips):
            P = np.load(run17 / "partial" / f"use_{c}.npz")
            own[mi, :, c] = band.law_factors(law, [P[f"store_{e17c.t.index(t)}_{bi}"] / 255.0 for t in T])[1, 1]
    rho = np.load(run172 / "records" / f"law_{bi}.npz")["rho17"][[x[0] for x in ARMS].index(MAIN_ARM), 1, 1]
    out["law"] = rho[[E172Config().t.index(t) for t in T]][:, :e161c.chips]
    return out | {"law_own": own}


def worker(arg):
    kind, i, run_dir = arg[0], arg[1], arg[-1]
    out = run_dir / "records" / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = tile_job(*arg[1:-1])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


def tables(run_dir, runs, e, T, cases, blocks, ids, tiles, checks):
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in ids]
    old = {n: [np.load(r / "records" / f"tile_{b}.npz") for b in ids] for n, r in runs.items()}
    old = {n: [{k: z[k][:, c161.RULES.index(RULE)] for k in ("healthy", "faulty")} for z in v] for n, v in old.items()}
    su, layer = np.array([blocks[b][0].split(".")[0] for b in ids]), [blocks[b][0] for b in ids]
    stages = [s for s in STAGES if s in set(su)]
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    tw, ck = np.array([tiles[n] / layer.count(n) for n in layer]), np.array([checks[s] for s in stages], float)
    rows_r, rows_d, V = [], [], {}
    for ci, (run, j, name, _, _) in enumerate(cases):
        for width in WIDTHS:
            if width == "law_own" and name not in OWN:
                continue
            for ti, t in enumerate(T):
                base, h, D = {"run": run, "condition": name, "width": width, "t_rel": t}, [], []
                for z, o in zip(R, old[run]):
                    q, q0 = band.shrunk(z["ms"][ci]), band.shrunk(z["first"][ci])      # ages x chips x groups, chips x groups
                    rho = {"law": z["law"], "law_own": z["law_own"][OWN.index(name)] if name in OWN else None}.get(width)
                    f = np.ones_like(q[ti]) if width == "measured" else q[ti] / (q0 * rho[ti][:, None])
                    h.append((o["healthy"][j, ti] * f[:, None, :] > 1.0).mean())
                    D.append((o["faulty"][j, ti] * f[np.arange(len(f)), z["group"]][:, None, None] > 1.0).mean(axis=(0, 1)))
                h, D = np.array(h), np.stack(D)
                st = np.stack([(W * h)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1)
                V[run, name, width, ti] = st @ (ck / ck.sum())
                for part, x in [(s, st[:, i]) for i, s in enumerate(stages)] + [("network", V[run, name, width, ti])]:
                    est, lo, hi = e17.interval(x, e.level)
                    rows_r.append({**base, "part": part, "windows_reported": est, "lo": lo, "hi": hi})
                for fault, x in [(f_, D[:, i]) for i, f_ in enumerate(FAULTS)] + [("nine", D[:, HARM].mean(axis=1))]:
                    est, lo, hi = e17.interval((W @ (tw * x)) / (W @ tw), e.level)
                    rows_d.append({**base, "fault": fault, "tiles": est, "lo": lo, "hi": hi})
    tp, prim = T.index(e.t_primary), []
    claims = [(f"P{i + 1}", f"windows of healthy groups reported over the network, width of the law, {n} minus base, t/t0 = {e.t_primary:g}", V[r, n, MAIN, tp] - V[r, "base", MAIN, tp]) for i, (r, n) in enumerate(CLAIMS)]
    p = [e17.p_value(v) for _, _, v in claims]
    for (pid, what, v), a, b in zip(claims, p, net14.holm(p)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("rates", rows_r), ("detection", rows_d), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_r, rows_d, prim


def main() -> int:
    global _D, _LAWS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E16.3")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17, run172 = E163Config(), ROOT / E17_RUN, ROOT / E172_RUN
    runs = {"E16.1": ROOT / E161_RUN, "E16.2": ROOT / E162_RUN}
    e161c, e162c = c161.E161Config(), c162.E162Config()
    e17c, e15, e14 = plan17(run17)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = J["blocks"]["use"]
    ids = list(range(len(use)))
    if args.smoke:
        first = {}
        for i, b in enumerate(use):
            first.setdefault(b[0].split(".")[0], i)
        ids, e = sorted(first.values()), dataclasses.replace(e, compared=(0,), n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E16.3/E16_3_computed_width.py", "E16.3/E16_3_config.py", "E16.3/E16_3_protocol.md", "E16.3/independent/e163_check.py",
                                        "E16.1/E16_1_departures.py", "E16.1/E16_1_config.py", "E16.2/E16_2_conversion.py", "E16.2/E16_2_config.py", "E16/E16_nonideal.py", "E16/E16_config.py",
                                        "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E11/E11_false_alarm_control.py",
                                        "E11/E11_config.py", "E9/E9_config.py"))
                           + [run17 / "limits.csv", run172 / "config.json"] + [r / "rates.csv" for r in runs.values()])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E16.3: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e16_3": dataclasses.asdict(e), "e17_run": run17.name, "e17_2_run": run172.name, "runs": {k: v.name for k, v in runs.items()}, "tiles": ids,
                                  "t": e161c.t, "chips": e161c.chips, "cases": [(r, j, n) for r, j, n, _, _ in CASES], "widths": WIDTHS, "own": OWN, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CASES)} cases, {len(WIDTHS)} widths, {len(e161c.t)} ages")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    _D, _LAWS = e17.Design(e17c, e14, e15), {}
    for model in OWN:
        i = next(i for i, v in enumerate(E11_VARIANTS) if v[1] == model and v[2] == E11_VARIANTS[0][2])
        lw = build_laws(i, E11_VARIANTS[i], E9Config(), E11Config(), list(e161c.t))
        _LAWS[model] = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("network and laws ready (%.0f s)", time.perf_counter() - t0)
    lim = {s: limits17(run17, (RULE,), "stage")[RULE, s] for s in STAGES}
    job = lambda i, cases, windows: (i, use[i], e, e161c, e162c, e17c, e15, e14, run17, runs["E16.1"], run172, lim, cases, windows)  # noqa: E731
    pooled([("tile", *job(i, CASES, False), run_dir) for i in ids], e, log, t0, worker)
    pooled([("windows", *job(i, CASES, True), run_dir) for i in e.compared], e, log, t0, worker)
    bad = n = 0
    for i in e.compared:
        z, r = np.load(run_dir / "records" / f"windows_{i}.npz"), np.load(run_dir / "records" / f"tile_{i}.npz")
        for ci, (run, j, *_) in enumerate(CASES):
            o = np.load(runs[run] / "records" / f"tile_{i}.npz")
            for k in ("healthy", "faulty"):
                bad, n = bad + int((o[k][j, c161.RULES.index(RULE)] != z[k][ci]).sum()), n + z[k][ci].size
        bad += int((z["ms"] != r["ms"]).sum() + (z["first"] != r["first"]).sum())
    log.info("R0: window values of %d tiles under every case equal the records of E16.1 and E16.2: %d of %d differ", len(e.compared), bad, n)
    rows_r, rows_d, prim = tables(run_dir, runs, e, e161c.t, CASES, use, ids, J["tiles"], J["checks"])
    if not args.smoke:
        gap = 0.0
        for name, r in runs.items():
            with open(r / "rates.csv", encoding="utf-8") as fh:
                ref = {(x["condition"], float(x["t_rel"]), x["part"]): float(x["windows_reported"]) for x in csv.DictReader(fh) if x["rule"] == RULE}
            gap = max([gap] + [abs(x["windows_reported"] - ref[x["condition"], x["t_rel"], x["part"]]) for x in rows_r if x["run"] == name and x["width"] == "measured"])
        log.info("R0: rates with the measured width equal those of E16.1 and E16.2: largest difference %.2e", gap)
    for r in rows_r:
        if r["part"] == "network" and r["t_rel"] == e.t_primary:
            nine = next(x for x in rows_d if (x["run"], x["condition"], x["width"], x["t_rel"], x["fault"]) == (r["run"], r["condition"], r["width"], e.t_primary, "nine"))
            log.info("%s %s, width %s: windows of healthy groups reported %.4f (%.4f to %.4f), nine faults %.3f", r["run"], r["condition"], r["width"], r["windows_reported"], r["lo"], r["hi"], nine["tiles"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
