#!/usr/bin/env python3
"""E16.4: the band in the running network when half or all of the read noise is new in every input, with the limits and the law unchanged.

Run from the project root:

    python experiments/E16.4/E16_4_read_noise.py              (full run)
    python experiments/E16.4/E16_4_read_noise.py --smoke      (pipeline check, four tiles, two chips)
    python experiments/E16.4/E16_4_read_noise.py --resume results/E16.4/<runstamp>

Needs the runs of E17 (partial/, records/) and E17.2 (records/law_*.npz). Outputs per run: results/E16.4/<runstamp>/{config.json,
rates.csv, detection.csv, primary.csv, records/*.npz}, logs/E16.4/E16.4_<runstamp>.log.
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
from E9_config import E9Config  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, limits17, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS, OFFSETS as ALL_OFFSETS  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E16_config import E16Config  # noqa: E402
from E16_2_conversion import Chain  # noqa: E402
from E17_config import ARMS, MAIN_ARM, STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E16_4_config import CONDITIONS, E172_RUN, E17_RUN, MAIN, WIDTHS, E164Config  # noqa: E402

EXP, P1 = "E16.4", ALL_OFFSETS.index("p1")
NAMES = [c[0] for c in CONDITIONS]
HARM = [i for i, f in enumerate(FAULTS) if f.startswith("adc_") or f == "data_line_open"]
_D = None


def tile_job(bi, b, e, e17c, e15, e14, run17, lim):
    """Window values over the limits with the width measured at the last renewal, per condition, age, chip, window and group or
    fault, and the mean squares of the test inferences behind that width."""
    Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    Xd = np.load(run17 / "partial" / "design.npz")[f"use{bi}"] / 255.0
    K, w, s17, L = Wb.shape[1] // e14.m, e15.window, e17c.seed_base, lim[b[0].split(".")[0]]
    shape = (len(CONDITIONS), len(e.t), e.chips, e15.eval_runs[0] * e15.eval_runs[1] // w)
    out = {"healthy": np.zeros((*shape, K), np.float32), "faulty": np.zeros((*shape, len(FAULTS)), np.float32), "ms": np.zeros((*shape[:3], K)), "group": np.zeros(e.chips, np.int32)}
    for c in range(e.chips):
        P = np.load(run17 / "partial" / f"use_{c}.npz")
        for ci, (_, cond) in enumerate(CONDITIONS):
            A = Chain(Wb, Xd, dict(cond), e15, e14, E9Config(), E16Config(), np.random.SeedSequence([s17, 1, 1, bi, c]), np.random.SeedSequence([e.seed_base, 1, bi, c, ci]))
            fp = e142m.sites(bi, c, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=s17), dataclasses.replace(E142Config(), seed_base=s17))
            out["group"][c] = fp["g"]
            for ti, t in enumerate(e.t):
                i17 = e17c.t.index(t)
                A.base = A.rng = np.random.default_rng(np.random.SeedSequence([s17, 2, 1, bi, c, i17]))
                Xs, X = P[f"store_{i17}_{bi}"] / 255.0, P[f"use_{i17}_{bi}"] / 255.0
                Xl, Xt = Xs[:e15.n_learn], Xs[e15.n_learn:]
                S, k = A.use(t, Xl, Xt, A.renew(max(t / 2.0, 1.0), Xl, Xt))
                out["ms"][ci, ti, c] = k["all"][P1]
                q = band.shrunk(k["all"][P1])
                cs, s, cd, ck, z = A.healthy(X, S, False)
                fc, fs = A.faulty(X, S, False, z, cd, ck, fp)
                for u, div, dst in ((A.statistics(X, cs, s, k, slice(None))[P1], q, "healthy"), (A.statistics(X, fc, fs, k, slice(fp["g"], fp["g"] + 1))[P1], q[fp["g"]], "faulty")):
                    r, m = e15m.window_mr(u / div, w)
                    out[dst][ci, ti, c] = np.maximum(r / L[0], np.sqrt(m / L[1]))
                A.cool()
    return out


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


def tables(run_dir, run172, e, blocks, ids, tiles, checks):
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in ids]
    i2 = [E172Config().t.index(t) for t in e.t]
    law = [np.load(run172 / "records" / f"law_{b}.npz")["rho17"][[x[0] for x in ARMS].index(MAIN_ARM), 1, 1][i2][:, :e.chips] for b in ids]
    su, layer = np.array([blocks[b][0].split(".")[0] for b in ids]), [blocks[b][0] for b in ids]
    stages = [s for s in STAGES if s in set(su)]
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    tw, ck = np.array([tiles[n] / layer.count(n) for n in layer]), np.array([checks[s] for s in stages], float)
    rows_r, rows_d, V, N = [], [], {}, {}
    for ci, name in enumerate(NAMES):
        for width in WIDTHS:
            for ti, t in enumerate(e.t):
                key, h, D = {"new_in_every_input": name, "width": width, "t_rel": t}, [], []
                for z, rho in zip(R, law):
                    q = band.shrunk(z["ms"][ci])
                    f = np.ones_like(q[ti]) if width == "measured" else q[ti] / (q[0] * rho[ti][:, None])
                    h.append((z["healthy"][ci, ti] * f[:, None, :] > 1.0).mean())
                    D.append((z["faulty"][ci, ti] * f[np.arange(len(f)), z["group"]][:, None, None] > 1.0).mean(axis=(0, 1)))
                h, D = np.array(h), np.stack(D)
                st = np.stack([(W * h)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1)
                V[name, width, ti] = st @ (ck / ck.sum())
                for part, x in [(s, st[:, i]) for i, s in enumerate(stages)] + [("network", V[name, width, ti])]:
                    rows_r.append({**key, "part": part, **dict(zip(("windows_reported", "lo", "hi"), e17.interval(x, e.level)))})
                for fault, x in [(f_, D[:, i]) for i, f_ in enumerate(FAULTS)] + [("nine", D[:, HARM].mean(axis=1))]:
                    N[name, width, ti, fault] = (W @ (tw * x)) / (W @ tw)
                    rows_d.append({**key, "fault": fault, **dict(zip(("tiles", "lo", "hi"), e17.interval(N[name, width, ti, fault], e.level)))})
    tp, prim = e.t.index(e.t_primary), []
    claims = [("P1", f"windows of healthy groups reported over the network, width of the law, all minus state, t/t0 = {e.t_primary:g}", V["all", MAIN, tp] - V["state", MAIN, tp]),
              ("P2", f"nine faults, width of the law, all minus state, t/t0 = {e.t_primary:g}", N["all", MAIN, tp, "nine"] - N["state", MAIN, tp, "nine"])]
    p = [e17.p_value(v) for _, _, v in claims]
    for (pid, what, v), a, b in zip(claims, p, net14.holm(p)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for n, rows in (("rates", rows_r), ("detection", rows_d), ("primary", prim)):
        net14.write_csv(run_dir / f"{n}.csv", rows)
    return rows_r, rows_d, prim


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E16.4")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17, run172 = E164Config(), ROOT / E17_RUN, ROOT / E172_RUN
    e17c, e15, e14 = plan17(run17)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = J["blocks"]["use"]
    ids = list(range(len(use)))
    if args.smoke:
        first = {}
        for i, b in enumerate(use):
            first.setdefault(b[0].split(".")[0], i)
        ids, e = sorted(first.values()), dataclasses.replace(e, chips=2, n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E16.4/E16_4_read_noise.py", "E16.4/E16_4_config.py", "E16.4/E16_4_protocol.md", "E16.4/independent/e164_check.py", "E16.2/E16_2_conversion.py", "E16.2/E16_2_config.py",
                                        "E16/E16_nonideal.py", "E16/E16_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E9/E9_config.py"))
                           + [run17 / "limits.csv", run17 / "rates.csv", run172 / "config.json"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E16.4: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e16_4": dataclasses.asdict(e), "e17_run": run17.name, "e17_2_run": run172.name, "conditions": CONDITIONS, "widths": WIDTHS, "tiles": ids, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CONDITIONS)} conditions, {len(WIDTHS)} widths, {len(e.t)} ages, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    _D = e17.Design(e17c, e14, e15)
    lim = {s: limits17(run17, ("p1_shrunk",), "stage")["p1_shrunk", s] for s in STAGES}
    rest = (e, e17c, e15, e14, run17, lim, run_dir)
    pooled([("tile", i, use[i], *rest) for i in ids], e, log, t0, worker)
    bad = n = 0
    ui, ai = e17.NAMES.index("p1_shrunk"), [x[0] for x in ARMS].index(MAIN_ARM)
    for i in ids:                                                              # E17 kept the two sums, not their value over the limits
        z, r, L = np.load(run_dir / "records" / f"tile_{i}.npz")["healthy"][0], np.load(run17 / "records" / f"ev_{i}.npz")["healthy"][ai, ui], lim[use[i][0].split(".")[0]]
        r = r[[e17c.t.index(t) for t in e.t]][:, :e.chips]
        v = np.maximum(r[..., 0] / L[0], np.sqrt(r[..., 1] / L[1]))
        bad, n = bad + int((np.abs(v - z) > 2e-3 * np.maximum(v, 1e-2)).sum()), n + z.size
    log.info("R0: window values of healthy groups without new noise equal E17's within the rounding of those: %d of %d differ", bad, n)
    again, old = tile_job(ids[0], use[ids[0]], *rest[:-1]), np.load(run_dir / "records" / f"tile_{ids[0]}.npz")
    log.info("R2: first tile computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    rows_r, rows_d, prim = tables(run_dir, run172, e, use, ids, J["tiles"], J["checks"])
    for r in rows_r:
        if r["part"] == "network":
            x = next(x for x in rows_d if (x["new_in_every_input"], x["width"], x["t_rel"], x["fault"]) == (r["new_in_every_input"], r["width"], r["t_rel"], "nine"))
            log.info("noise new in every input: %s, width %s, t/t0 %g: healthy windows reported %.4f (%.4f to %.4f), nine faults %.3f", r["new_in_every_input"], r["width"], r["t_rel"], r["windows_reported"], r["lo"], r["hi"], x["tiles"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
