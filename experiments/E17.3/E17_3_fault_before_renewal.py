#!/usr/bin/env python3
"""E17.3: what a renewal of the band takes from a fault that is already there, with the width from the variance law and with
the width measured at the renewal.

Run from the project root:

    python experiments/E17.3/E17_3_fault_before_renewal.py              (full run)
    python experiments/E17.3/E17_3_fault_before_renewal.py --smoke --e172 results/E17.2/<smoke run>      (pipeline check)
    python experiments/E17.3/E17_3_fault_before_renewal.py --resume results/E17.3/<runstamp>

Needs the runs of E17 and E17.2 with their records and input codes. Outputs per run: results/E17.3/<runstamp>/{config.json,
detection.csv, nine.csv, groups.csv, primary.csv, records/*.npz}, logs/E17.3/E17.3_<runstamp>.log.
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
from E14_2_config import FAULTS, E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS as FAULTS_2  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import RULES as RULES_2, E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E17_3_config import E17_2_RUN, MAIN, ROWS, RULES, WHEN, E173Config  # noqa: E402

EXP = "E17.3"
OI, HARM = band.OI, e17.HARM                                  # centre at zero and at the probe; E15's nine faults


# ---------------------------------------------------------------------------
# one tile
# ---------------------------------------------------------------------------

def renewal(A, t, Xs, n_learn, corr):
    """Renewal of E17 that also returns the read states of the probe and of the test inferences."""
    states, read = [], A.read
    A.read = lambda age: states.append(read(age)) or states[-1]
    k = e17.renewal(A, t, Xs[:n_learn], Xs[n_learn:], corr)
    A.read = read
    return k, states


def renewed_with(A, k, states, Xt, f, fp):
    """The same renewal with the fault f present: probe residual of its group, and the mean square of the test inferences of
    every group with the probe's centre."""
    healthy = [A.healthy(X, S, False)[2:4] for X, S in ((A.p[None], states[0]), (Xt, states[1]))]
    ms, P = k["all"][OI[1]].copy(), 0.0
    for g in range(A.K) if f in ROWS else (fp["g"],):
        q = dict(fp, g=g)
        _, c, s = A.group(A.p[None], states[0], f, q, *healthy[0], None)
        Pg = float((c - s)[0, 0])
        X, c, s = A.group(Xt, states[1], f, q, *healthy[1], None)
        ms[g] = (((c - s)[:, 0] - X.sum(axis=1) / A.p.sum() * Pg) ** 2).mean()
        P = Pg if g == fp["g"] else P
    return P, ms


def tile_job(bi, blocks, e, e2, e17c, e15, e14, run17, run2, run_dir):
    """Window statistics of the group with a fault over the width measured at t0, for a fault after and before the renewal, and
    the mean squares of a renewal with the fault."""
    Wb, Xd = band.tile(bi, blocks, run17, e15, e14)
    K, w, nw = Wb.shape[1] // e14.m, e15.window, e15.eval_runs[0] * e15.eval_runs[1] // e15.window
    nT, old = len(e.t), np.load(run2 / "records" / f"tile_{bi}.npz")
    F, ms = np.zeros((3, nT, e2.chips, nw, len(FAULTS), 2), np.float32), np.zeros((nT, e2.chips, len(FAULTS), K))
    for d in range(e2.chips):
        c = e2.first_chip + d
        P = np.load(run2 / "partial" / f"chip_{c}.npz")
        A = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e17c.seed_base, 1, 1, bi, c]))
        fp = e142m.sites(bi, c, A.R, K, A.m, dataclasses.replace(E151Config(), seed_base=e17c.seed_base), dataclasses.replace(E142Config(), seed_base=e17c.seed_base))
        g, s0 = fp["g"], band.shrunk(old["ms"][:, 0, d])                       # centre x group
        for ti, t in enumerate(e.t):
            i2 = e2.t.index(t)
            A.rng = np.random.default_rng(np.random.SeedSequence([e17c.seed_base, 2, 1, bi, c, e17c.t.index(t)]))
            Xs, X = P[f"store_{i2}_{bi}"] / 255.0, P[f"use_{i2}_{bi}"] / 255.0
            k, states = renewal(A, t / 2.0, Xs, e15.n_learn, e2.corr)
            S = A.read(t)
            _, _, cd, ck, _ = A.healthy(X, S, False)
            for fi, f in enumerate(FAULTS):
                X_, cg, sg = A.group(X, S, f, fp, cd, ck, None)
                r, a = (cg - sg)[:, 0], X_.sum(axis=1) / A.p.sum()
                Pf, ms[ti, d, fi] = renewed_with(A, k, states, Xs[e15.n_learn:], f, fp)
                for v, (oi, centre) in enumerate(((0, 0.0), (1, k["P"][g]), (1, Pf))):
                    F[v, ti, d, :, fi] = e17.three(((r - a * centre) / s0[oi, g])[:, None], w)[:, 0, :2]
    return {"faulty": F, "ms": ms}


def worker(arg):
    i, run_dir = arg[1], arg[-1]
    out = run_dir / "records" / f"tile_{i}.npz"
    if out.exists():
        return f"tile_{i}", 0.0
    t0 = time.perf_counter()
    rec = tile_job(*arg[1:])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"tile_{i}", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def scaled(x, r):
    return x * np.concatenate([r, r * r], axis=-1).astype(np.float32)


def tables(run_dir, run17, run2, e, e2, e17c, e15, J):
    blocks = J["blocks"]
    T = e17.Tables(run17, dataclasses.replace(e17c, n_boot=e.n_boot), e15, {"dev": blocks["dev"], "use": blocks["use"]}, J["tiles"], J["checks"])
    T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    old = [dict(np.load(run2 / "records" / f"tile_{b}.npz")) for b in range(len(T.su))]
    new = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in range(len(T.su))]
    a, ui = [x[0] for x in ARMS].index(MAIN_ARM), {"none": e17.NAMES.index("none_shrunk"), "p1": e17.NAMES.index("p1_shrunk")}
    spec, seen, rows_d, rows_9 = {n: (o, w) for n, o, w in RULES_2}, {}, [], []
    for rule in RULES:
        off, width = spec[rule]
        o, L = band.OFFSETS.index(off), T.limits(a, ui[off], "stage")
        for ti, t in enumerate(e.t):
            i2, fac = e2.t.index(t), np.empty((e.n_boot + 1, len(T.su)))
            for s in T.stages:                                                # factor per stage on both limits at 1 % of the healthy windows
                ids = np.nonzero(T.su == s)[0]
                v = [T.level(band.scaled(old[b]["healthy"][o, i2], band.factor(width, o, old[b]["ms"], old[b]["rho"])[i2][:, None, :]), L[0, b]).ravel() for b in ids]
                fac[:, ids] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), T.Wu, 1.0 - e.alpha_window)[:, None]
            for when in WHEN:
                for fi, f in enumerate(FAULTS):
                    X = []
                    for r2, r3 in zip(old, new):
                        g = r2["group"]
                        r = band.factor(width, o, r2["ms"], r2["rho"], g)[i2]
                        if width == "measured" and when == "before":
                            at = np.arange(len(g)), g
                            r = band.shrunk(r2["ms"][o, 0])[at] / band.shrunk(r3["ms"][ti, :, fi])[at]
                        X.append(scaled(r3["faulty"][0 if o == 0 else 1 + WHEN.index(when), ti, :, :, fi], r[:, None, None]))
                    sh = T.shares([np.concatenate([x, x[..., :1]], axis=-1) for x in X], L)
                    m = np.stack([(T.level(x, L[0, b]).ravel()[None] > fac[:, [b]]).mean(axis=1) for b, x in enumerate(X)], axis=1)
                    seen[rule, when, "t0", ti, f], seen[rule, when, "matched", ti, f] = T.average(sh, "tiles"), T.average(m, "tiles")
                    row = {"rule": rule, "fault_present": when, "t_rel": t, "fault": f}
                    for h, k in (("t0", ""), ("matched", "matched_")):
                        row[f"{k}tiles"], row[f"{k}lo"], row[f"{k}hi"] = e17.interval(seen[rule, when, h, ti, f], e.level)
                    rows_d.append(row)
                for h in ("t0", "matched"):
                    seen[rule, when, h, ti, "nine"] = np.mean([seen[rule, when, h, ti, f] for f in HARM], axis=0)
                    est, lo, hi = e17.interval(seen[rule, when, h, ti, "nine"], e.level)
                    rows_9.append({"rule": rule, "fault_present": when, "limits": h, "t_rel": t, "nine_tiles": est, "lo": lo, "hi": hi})
    # the healthy groups of E17.2 one by one: how unevenly the reports are spread, and what a tile of 8 groups reports
    rows_g = []
    for rule in RULES:
        off, width = spec[rule]
        o, L = band.OFFSETS.index(off), T.limits(a, ui[off], "stage")[0]
        for i2, t in enumerate(e2.t):
            hit = []
            for b, r in enumerate(old):
                x = band.scaled(r["healthy"][o, i2], band.factor(width, o, r["ms"], r["rho"])[i2][:, None, :])
                hit.append((x[..., 0] > L[b, 0]) | (x[..., 1] > L[b, 1]))      # chips x windows x groups
            net = lambda v: float(np.array([np.mean([v[b] for b in np.nonzero(T.su == s)[0]]) for s in T.stages]) @ T.stage_w)  # noqa: E731,B023
            share = np.concatenate([h.mean(axis=1).ravel() for h in hit])
            top = np.sort(share)[::-1][:round(0.1 * share.size)].sum()
            rows_g.append({"rule": rule, "t_rel": t, "groups": share.size, "never": float((share == 0).mean()), "above_0.05": float((share > 0.05).mean()),
                           "above_0.5": float((share > 0.5).mean()), "largest": float(share.max()), "reports_from_top_tenth": float(top / max(share.sum(), 1e-12)),
                           "group_window": net([h.mean() for h in hit]), "tile_window": net([h.any(axis=2).mean() for h in hit]),
                           "tile_window_if_independent": net([1.0 - (1.0 - h.mean()) ** h.shape[2] for h in hit])})
    tp, at = e.t.index(e.t_primary), f"t/t0 = {e.t_primary:g}"
    N = lambda rule, when, f: seen[rule, when, "matched", tp, f]  # noqa: E731
    claims = [("P1", f"nine faults present before the renewal, {MAIN} minus probe_measured, {at}", N(MAIN, "before", "nine") - N("probe_measured", "before", "nine")),
              ("P2", "bit 5 stuck at 1, the same", N(MAIN, "before", "adc_5_1") - N("probe_measured", "before", "adc_5_1")),
              ("P3", "checksum device stuck, the same", N(MAIN, "before", "checksum_device_stuck") - N("probe_measured", "before", "checksum_device_stuck")),
              ("P4", f"data line open, {MAIN}, before minus after the renewal, {at}", N(MAIN, "before", "data_line_open") - N(MAIN, "after", "data_line_open")),
              ("P5", "nine faults, the same", N(MAIN, "before", "nine") - N(MAIN, "after", "nine"))]
    p, prim = [e17.p_value(v) for _, _, v in claims], []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": p_, "p_holm": ph})
    for name, rows in (("detection", rows_d), ("nine", rows_9), ("groups", rows_g), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    # the faults that E17.2 has as well, after the renewal
    worst = max(float(np.abs(n["faulty"][o, ti, :, :, FAULTS.index(f)] - r["faulty"][o, e2.t.index(t), :, :, FAULTS_2.index(f), :2]).max())
                for r, n in zip(old, new) for o in (0, 1) for ti, t in enumerate(e.t) for f in FAULTS_2 if f in FAULTS)
    return rows_9, prim, worst


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e172", default=E17_2_RUN, help="run of E17.2 with its files in partial/ and records/")
    ap.add_argument("--out", default="results/E17.3")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run2 = E173Config(), (ROOT / args.e172).resolve()
    p2 = json.loads((run2 / "config.json").read_text(encoding="utf-8"))["plan"]
    e2 = E172Config(**{k_: tuple(v) if isinstance(v, list) else v for k_, v in p2["e17_2"].items()})
    run17 = ROOT / "results" / "E17" / p2["e17_run"]
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e, e15 = dataclasses.replace(e, seed_base=20261249, t=(1e4,), n_boot=200), dataclasses.replace(e15, eval_runs=(2, 1000))
    h0 = net14.file_hashes(base_inputs(("E17.3/E17_3_fault_before_renewal.py", "E17.3/E17_3_config.py", "E17.3/E17_3_protocol.md", "E17.3/independent/e173_check.py",
                                        "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py",
                                        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py"))
                           + [run17 / "limits.csv", run2 / "config.json", run2 / "detection.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.3: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_3": dataclasses.asdict(e), "e17_2_run": run2.name, "e17_run": run17.name, "rules": RULES, "when": WHEN, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(RULES)} rules, {len(FAULTS)} faults, {len(e.t)} ages, arrays of E17.2")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = [tuple(b) for b in J["blocks"]["use"]]
    band._D = e17.Design(e17c, e14, e15)
    log.info("network ready (%.0f s)", time.perf_counter() - t0)
    common = (use, e, e2, e17c, e15, e14, run17, run2, run_dir)
    pooled([("tile", b) + common for b in range(len(use))], e, log, t0, worker)
    nine, prim, worst = tables(run_dir, run17, run2, e, e2, e17c, e15, J)
    log.info("R0: windows of the faults in common with E17.2, fault after the renewal: largest difference %.2e", worst)
    again, old = tile_job(0, *common), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in nine:
        if r["limits"] == "matched":
            log.info("%s, fault %s the renewal, t/t0 %g: nine faults %.4f (%.4f to %.4f)", r["rule"], r["fault_present"], r["t_rel"], r["nine_tiles"], r["lo"], r["hi"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
