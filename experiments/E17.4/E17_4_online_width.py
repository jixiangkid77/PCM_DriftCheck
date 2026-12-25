#!/usr/bin/env python3
"""E17.4: exact equality, a constant tolerance and online estimates of the width against the band in the running network, and
what each of them does after a fault has appeared.

Run from the project root:

    python experiments/E17.4/E17_4_online_width.py              (full run)
    python experiments/E17.4/E17_4_online_width.py --smoke --e172 results/E17.2/<smoke run>      (pipeline check)
    python experiments/E17.4/E17_4_online_width.py --resume results/E17.4/<runstamp>

Needs the runs of E17 and E17.2 with their records and input codes. Outputs per run: results/E17.4/<runstamp>/{config.json,
rates.csv, exact.csv, transient.csv, phases.csv, primary.csv, records/*.npz}, logs/E17.4/E17.4_<runstamp>.log.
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
from E17_4_config import E17_2_RUN, MAIN, PHASES, RULES, E174Config  # noqa: E402

EXP = "E17.4"
HARM = e17.HARM                                               # E15's nine faults
N9 = [FAULTS.index(f) for f in HARM]


# ---------------------------------------------------------------------------
# exact equality of the codes
# ---------------------------------------------------------------------------

def tile_job(bi, blocks, e, e2, e17c, e15, e14, run17, run2, run_dir):
    """Share of the inferences in which checksum output and scaled group sum, both rounded to the step of the data
    converters, differ, and the mean magnitude of the residual in these steps."""
    Wb, Xd = band.tile(bi, blocks, run17, e15, e14)
    K, nT = Wb.shape[1] // e14.m, len(e.t)
    out = {"differ": np.zeros((nT, e2.chips, K)), "size": np.zeros((nT, e2.chips, K)), "faulty": np.zeros((nT, e2.chips, len(FAULTS)))}
    for d in range(e2.chips):
        c = e2.first_chip + d
        P = np.load(run2 / "partial" / f"chip_{c}.npz")
        A = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e17c.seed_base, 1, 1, bi, c]))
        fp = e142m.sites(bi, c, A.R, K, A.m, dataclasses.replace(E151Config(), seed_base=e17c.seed_base), dataclasses.replace(E142Config(), seed_base=e17c.seed_base))
        for ti, t in enumerate(e.t):
            A.rng = np.random.default_rng(np.random.SeedSequence([e17c.seed_base, 2, 1, bi, c, e17c.t.index(t)]))
            i2 = e2.t.index(t)
            Xs, X = P[f"store_{i2}_{bi}"] / 255.0, P[f"use_{i2}_{bi}"] / 255.0
            e17.renewal(A, max(t / 2.0, 1.0), Xs[:e15.n_learn], Xs[e15.n_learn:], e2.corr)          # the draws of the renewal come first
            S = A.read(t)
            cs, s, cd, ck, _ = A.healthy(X, S, False)
            out["differ"][ti, d] = (np.rint(cs / A.q) != np.rint(s / A.q)).mean(axis=0)
            out["size"][ti, d] = np.abs((cs - s) / A.q).mean(axis=0)
            for fi, f in enumerate(FAULTS):
                _, cg, sg = A.group(X, S, f, fp, cd, ck, None)
                out["faulty"][ti, d, fi] = (np.rint(cg / A.q) != np.rint(sg / A.q)).mean()
    return out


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
# online width
# ---------------------------------------------------------------------------

def gain(constant, w):
    """Weight of the last window in the exponentially weighted mean over the inferences."""
    return 1.0 - (1.0 - 1.0 / constant) ** w


def stream(q, a, m):
    """Estimate before every window (windows on axis 1 of q, the mean squares in units of the width of t0) and after the last."""
    out = np.empty_like(q)
    for i in range(q.shape[1]):
        out[:, i] = m
        m = (1.0 - a) * m + a * q[:, i]
    return out, m


def online(x, kind, w, y=None, g=None):
    """Window statistics (chips x windows x groups x 2, over the width of t0) over the online width in the second pass through
    the windows; with y and g also those of the group g with a fault (chips x windows x faults x 2) that appears at the start of
    the second pass."""
    how, constant = kind
    a, q = gain(constant, w), x[..., 1]
    whole = lambda v: np.broadcast_to(v.mean(axis=2, keepdims=True), v.shape) if how == "tile" else v  # noqa: E731
    m0 = stream(whole(q), a, np.ones((q.shape[0], q.shape[2])))[1]
    m = stream(whole(q), a, m0)[0]
    sound = np.stack([x[..., 0] / np.sqrt(m), x[..., 1] / m], axis=-1)
    if y is None:
        return sound
    n, K = np.arange(len(g)), q.shape[2]
    if how == "tile":                                          # the other groups of the tile stay as they are
        rest = (q.sum(axis=2) - q[n, :, g])[..., None]
        seen, start = (rest + y[..., 1]) / K, m0[:, :1]
    else:
        seen, start = y[..., 1], m0[n, g][:, None]
    m = stream(seen, a, np.repeat(start, y.shape[2], axis=1))[0]
    return sound, np.stack([y[..., 0] / np.sqrt(m), y[..., 1] / m], axis=-1)


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables(run_dir, run17, run2, e, e2, e17c, e15, J):
    blocks, w = J["blocks"], e15.window
    T = e17.Tables(run17, dataclasses.replace(e17c, n_boot=e.n_boot), e15, {"dev": blocks["dev"], "use": blocks["use"]}, J["tiles"], J["checks"])
    T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    old = [dict(np.load(run2 / "records" / f"tile_{b}.npz")) for b in range(len(T.su))]
    new = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in range(len(T.su))]
    ai, ui = [x[0] for x in ARMS].index(MAIN_ARM), {"none": e17.NAMES.index("none_shrunk"), "p1": e17.NAMES.index("p1_shrunk")}
    pad = lambda x: np.concatenate([x, x[..., :1]], axis=-1).astype(np.float32)  # noqa: E731
    windows, seen, rows_r, rows_t, rows_p, rows_x = {}, {}, [], [], [], []
    phases = {k: (min(a, old[0]["faulty"].shape[3] // 2), min(b, old[0]["faulty"].shape[3])) for k, (a, b) in PHASES.items()}
    for rule, off, width in RULES:
        o = band.OFFSETS.index(off)
        if isinstance(width, tuple):
            L = np.empty((e.n_boot + 1, len(T.su), 3))
            for s in T.stages:
                ids = [i for i in range(len(T.sd)) if T.sd[i] == s]
                v = [online(T.cal[i][ai, ui[off], ..., :2].astype(float), width, w) for i in ids]
                own = np.concatenate([np.full(x[..., 0].size, i) for x, i in zip(v, ids)])
                for k in (0, 1):
                    L[:, T.su == s, k] = e17.weighted_quantile(np.concatenate([x[..., k].ravel() for x in v]), own, T.Wd, 1.0 - e17c.alpha_pair)[:, None]
            L[..., 2] = np.inf
        else:
            L = T.limits(ai, ui[off], "stage")
        for ti, t in enumerate(e.t):
            i2, H, F = e2.t.index(t), [], []
            for r in old:
                x, y = r["healthy"][o, i2, ..., :2].astype(float), r["faulty"][o, i2, ..., :2].astype(float)
                if isinstance(width, tuple):
                    x, y = online(x, width, w, y, r["group"])
                else:
                    f, fg = band.factor(width, o, r["ms"], r["rho"])[i2], band.factor(width, o, r["ms"], r["rho"], r["group"])[i2]
                    x = np.stack([x[..., 0] * f[:, None], x[..., 1] * f[:, None] ** 2], axis=-1)
                    y = np.stack([y[..., 0] * fg[:, None, None], y[..., 1] * fg[:, None, None] ** 2], axis=-1)
                H.append(pad(x))
                F.append(pad(y))
            st = T.by_stage(T.shares(H, L))
            windows[rule, ti] = st @ T.stage_w
            for part, v in [(s, st[:, i]) for i, s in enumerate(T.stages)] + [("network", windows[rule, ti])]:
                est, lo, hi = e17.interval(v, e.level)
                rows_r.append({"rule": rule, "t_rel": t, "part": part, "windows_reported": est, "lo": lo, "hi": hi})
            fac = np.empty((e.n_boot + 1, len(T.su)))
            for s in T.stages:                                                # factor per stage on both limits at 1 % of the healthy windows
                ids = np.nonzero(T.su == s)[0]
                v = [T.level(H[b], L[0, b]).ravel() for b in ids]
                fac[:, ids] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), T.Wu, 1.0 - e.alpha_window)[:, None]
            lev = [T.level(x, L[0, b]) for b, x in enumerate(F)]                                      # chips x windows x faults
            w1 = T.tile_w / T.tile_w.sum()
            for name, fi in [(f, [i]) for i, f in enumerate(FAULTS)] + [("nine", N9)]:
                curve = sum(w1[b] * (x[..., fi] > fac[0, b]).mean(axis=(0, 2)) for b, x in enumerate(lev))
                rows_t += [{"rule": rule, "t_rel": t, "fault": name, "window": i + 1, "matched_tiles": float(v)} for i, v in enumerate(curve)]
                for ph, (a, b_) in phases.items():
                    fixed = np.mean([T.shares([x[:, a:b_, i] for x in F], L) for i in fi], axis=0)
                    match = np.stack([(np.sort(x[:, a:b_, fi].ravel())[None, :] > fac[:, [b]]).mean(axis=1) for b, x in enumerate(lev)], axis=1)
                    seen[rule, ph, ti, name] = T.average(match, "tiles")
                    row = {"rule": rule, "t_rel": t, "fault": name, "windows": f"{a + 1}-{b_}", "phase": ph}
                    for k, v in (("", T.average(fixed, "tiles")), ("matched_", seen[rule, ph, ti, name])):
                        row[f"{k}tiles"], row[f"{k}lo"], row[f"{k}hi"] = e17.interval(v, e.level)
                    rows_p.append(row)
    for ti, t in enumerate(e.t):
        for name, val in (("differ", lambda r: r["differ"][ti].mean()), ("bound", lambda r: np.minimum(r["size"][ti], 1.0).mean()), ("size", lambda r: r["size"][ti].mean())):  # noqa: B023
            v = T.by_stage(np.repeat(np.array([[val(r) for r in new]]), e.n_boot + 1, axis=0)) @ T.stage_w
            est, lo, hi = e17.interval(v, e.level)
            rows_x.append({"t_rel": t, "quantity": {"differ": "sound groups, inferences reported", "bound": "sound groups, mean of the residual in steps, at most 1", "size": "sound groups, mean magnitude of the residual in steps"}[name], "value": est, "lo": lo, "hi": hi})
        v = T.average(np.repeat(np.array([[r["faulty"][ti][:, N9].mean() for r in new]]), e.n_boot + 1, axis=0), "tiles")
        est, lo, hi = e17.interval(v, e.level)
        rows_x.append({"t_rel": t, "quantity": "nine faults, inferences reported", "value": est, "lo": lo, "hi": hi})
    tp, at = e.t.index(e.t_primary), f"t/t0 = {e.t_primary:g}"
    N = lambda rule, ph: seen[rule, ph, tp, "nine"]  # noqa: E731
    claims = [("P1", f"nine faults from 4000 inferences after their onset on, {MAIN} minus online_group, {at}", N(MAIN, "late") - N("online_group", "late")),
              ("P2", "nine faults in the first 500 inferences, the same", N(MAIN, "first") - N("online_group", "first")),
              ("P3", "nine faults, online_group, from 4000 inferences on minus the first 500", N("online_group", "late") - N("online_group", "first")),
              ("P4", f"nine faults from 4000 inferences on, {MAIN} minus online_tile", N(MAIN, "late") - N("online_tile", "late")),
              ("P5", f"windows of healthy groups reported over the network, {MAIN} minus online_group", windows[MAIN, tp] - windows["online_group", tp])]
    p, prim = [e17.p_value(v) for _, _, v in claims], []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": p_, "p_holm": ph})
    for name, rows in (("rates", rows_r), ("exact", rows_x), ("transient", rows_t), ("phases", rows_p), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_r, rows_p, rows_x, prim


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e172", default=E17_2_RUN, help="run of E17.2 with its files in partial/ and records/")
    ap.add_argument("--out", default="results/E17.4")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run2 = E174Config(), (ROOT / args.e172).resolve()
    p2 = json.loads((run2 / "config.json").read_text(encoding="utf-8"))["plan"]
    e2 = E172Config(**{k_: tuple(v) if isinstance(v, list) else v for k_, v in p2["e17_2"].items()})
    run17 = ROOT / "results" / "E17" / p2["e17_run"]
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e, e15 = dataclasses.replace(e, seed_base=20261249, t=(1.0, 1e4), n_boot=200), dataclasses.replace(e15, eval_runs=(2, 1000))
    h0 = net14.file_hashes(base_inputs(("E17.4/E17_4_online_width.py", "E17.4/E17_4_config.py", "E17.4/E17_4_protocol.md", "E17.4/independent/e174_check.py",
                                        "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py",
                                        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py"))
                           + [run17 / "limits.csv", run2 / "config.json", run2 / "rates.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.4: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_4": dataclasses.asdict(e), "e17_2_run": run2.name, "e17_run": run17.name, "rules": RULES, "phases": PHASES, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(RULES)} rules and exact equality, {len(FAULTS)} faults, {len(e.t)} ages, arrays of E17.2")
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
    rates, phases, exact, prim = tables(run_dir, run17, run2, e, e2, e17c, e15, J)
    with open(run2 / "rates.csv", encoding="utf-8") as fh:
        ref = {(r["rule"], float(r["t_rel"])): float(r["windows_reported"]) for r in csv.DictReader(fh) if (r["chips"], r["part"]) == ("new", "network")}
    gap = max(abs(r["windows_reported"] - ref[{"constant": "zero_t0", "band": "probe_law"}[r["rule"]], r["t_rel"]]) for r in rates if r["rule"] in ("constant", "band") and r["part"] == "network")
    log.info("R0: healthy windows of constant and band equal those of E17.2: largest difference %.2e", gap)
    again, old = tile_job(0, *common), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in rates:
        if r["part"] == "network":
            log.info("%s, t/t0 %g: healthy windows reported over the network %.4f (%.4f to %.4f)", r["rule"], r["t_rel"], r["windows_reported"], r["lo"], r["hi"])
    for r in phases:
        if r["fault"] == "nine":
            log.info("%s, t/t0 %g, windows %s after the onset: nine faults at 1 %% of the healthy windows %.4f (%.4f to %.4f)", r["rule"], r["t_rel"], r["windows"], r["matched_tiles"], r["matched_lo"], r["matched_hi"])
    for r in exact:
        log.info("exact equality, t/t0 %g, %s: %.4f (%.4f to %.4f)", r["t_rel"], r["quantity"], r["value"], r["lo"], r["hi"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
