#!/usr/bin/env python3
"""E17.7: the width of the band from the median over the groups of a tile, against the variance law and the group's own spread.

Run from the project root:

    python experiments/E17.7/E17_7_tile_median.py              (full run)
    python experiments/E17.7/E17_7_tile_median.py --smoke      (pipeline check: 100 replicates)

Needs the records of the runs of E17, E17.2, E17.3, E17.6, E16.1, E16.2 and E16.3. No array is simulated again. Outputs per run:
results/E17.7/<runstamp>/{config.json, rates.csv, groups.csv, detection.csv, nine.csv, conditions.csv, primary.csv},
logs/E17.7/E17.7_<runstamp>.log.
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
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, start  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_config import ARMS, MAIN_ARM, STAGES  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E14_2_config import FAULTS  # noqa: E402
import E16_1_config as c161  # noqa: E402
import E16_3_computed_width as e163  # noqa: E402
from E17_7_config import CLAIMS, E161_RUN, E162_RUN, E163_RUN, E172_RUN, E173_RUN, E176_RUN, E17_RUN, MAIN, WHEN, WIDTHS, E177Config  # noqa: E402

EXP, O = "E17.7", band.OFFSETS.index("p1")
AXIS = {"healthy": 2, "ms": 2, "rho": 3, "group": 0}      # axis of the chips in a record of a tile
HARM = [f for f in FAULTS if f == "data_line_open" or (f.startswith("adc_"))]


def inverse(width, ms, ms0, rho):
    """Width of t0 over the width in use, per chip and group. ms, ms0: mean squares of the test inferences at the last renewal and at
    the renewal of t0 (chips x groups); rho: factor of the law (chips)."""
    if width == "law":
        return np.repeat(1.0 / rho[:, None], ms.shape[1], axis=1)
    if width == "measured":
        return band.shrunk(ms0) / band.shrunk(ms)
    return np.repeat(1.0 / np.median(np.sqrt(ms / ms0), axis=1, keepdims=True), ms.shape[1], axis=1)


def network(runs, e, e2, e17c, e15, J, log):
    """Chips 8 to 23: healthy windows; chips 8 to 15: 34 faults that appear after the last renewal or were there before it."""
    use, dev, out, V = J["blocks"]["use"], J["blocks"]["dev"], {k: [] for k in ("rates", "groups", "detection", "nine")}, {}
    first, new, more = [[dict(np.load(runs[k] / "records" / f"tile_{b}.npz")) for b in range(len(use))] for k in ("E17.2", "E17.3", "E17.6")]
    T = e17.Tables(runs["E17"], dataclasses.replace(e17c, n_boot=e.n_boot), e15, {"dev": dev, "use": use}, J["tiles"], J["checks"])
    T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    L = T.limits([x[0] for x in ARMS].index(MAIN_ARM), e17.NAMES.index("p1_shrunk"), "stage")
    R = [{k: np.concatenate([a[k], b[k]], axis=x) for k, x in AXIS.items()} for a, b in zip(first, more)]
    other = np.array([list(b) not in [list(x) for x in dev] for b in use])                   # tiles that did not set the limits, drawn among themselves
    Wo = e17.resamples(np.array([f"{s} {o}" for s, o in zip(T.su, other)]), e.n_boot, [e.seed_base, 11, 2])
    put = lambda name, key, v, col: out[name].append({**key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731
    for width in WIDTHS:
        for ti, t in enumerate(e.t):
            H = [band.scaled(r["healthy"][O, ti], inverse(width, r["ms"][O, ti], r["ms"][O, 0], r["rho"][O, 1, ti])[:, None, :]) for r in R]
            sh, key = T.shares(H, L), {"width": width, "t_rel": t}
            st = T.by_stage(sh)
            V["healthy", width, ti] = st @ T.stage_w
            for s, v in [(s, st[:, i]) for i, s in enumerate(T.stages)] + [("network", V["healthy", width, ti])]:
                put("rates", {**key, "tiles": "all", "part": s}, v, "windows_reported")
            for s in T.stages:                                                        # one draw of the tiles of a stage may hold none of them
                ids = np.nonzero((T.su == s) & other)[0]
                if ids.size:
                    w = Wo[:, ids]
                    put("rates", {**key, "tiles": "other", "part": s}, (w * sh[:, ids]).sum(axis=1) / w.sum(axis=1), "windows_reported")
            g = np.concatenate([((h[..., 0] > L[0, b, 0]) | (h[..., 1] > L[0, b, 1])).mean(axis=1).ravel() for b, h in enumerate(H)])
            out["groups"].append({**key, "groups": g.size, "never": float((g == 0).mean()), "often": float((g > e.often).mean()), "reports_from_often": float(g[g > e.often].sum() / g.sum()), "largest": float(g.max())})
            if t == 1.0:
                continue
            tf, fac = [1e2, 1e4, 1e6].index(t), np.empty((e.n_boot + 1, len(use)))
            keep8 = [band.scaled(r["healthy"][O, ti], inverse(width, r["ms"][O, ti], r["ms"][O, 0], r["rho"][O, 1, ti])[:, None, :]) for r in first]
            for s in T.stages:                                                        # factor per stage on both limits at 1 % of the healthy windows
                ids = np.nonzero(T.su == s)[0]
                v = [T.level(keep8[b], L[0, b]).ravel() for b in ids]
                fac[:, ids] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), T.Wu, 1.0 - e.alpha_window)[:, None]
            for wi, when in enumerate(WHEN):
                for fi, f in enumerate(FAULTS):
                    X = []
                    for a, n in zip(first, new):
                        ms = a["ms"][O, ti] if when == "after" else n["ms"][tf, :, fi]
                        r = inverse(width, ms, a["ms"][O, 0], a["rho"][O, 1, ti])[np.arange(len(a["group"])), a["group"]]
                        x = n["faulty"][1 + wi, tf, :, :, fi]
                        X.append(x * np.stack([r, r * r], axis=-1)[:, None].astype(np.float32))
                    m = np.stack([(T.level(x, L[0, b]).ravel()[None] > fac[:, [b]]).mean(axis=1) for b, x in enumerate(X)], axis=1)
                    V["fault", width, when, ti, f] = T.average(m, "tiles")
                    put("detection", {**key, "fault_present": when, "fault": f}, V["fault", width, when, ti, f], "matched_tiles")
                V["nine", width, when, ti] = np.mean([V["fault", width, when, ti, f] for f in HARM], axis=0)
                put("nine", {**key, "fault_present": when}, V["nine", width, when, ti], "matched_tiles")
        log.info("network: width %s", width)
    return out, V


def conditions(runs, e, J, log):
    """The cases of E16.3 with every width: healthy windows and the detection of the nine faults, limits of E17."""
    use, rows, V = J["blocks"]["use"], [], {}
    R = [dict(np.load(runs["E16.3"] / "records" / f"tile_{b}.npz")) for b in range(len(use))]
    old = {n: [np.load(runs[n] / "records" / f"tile_{b}.npz") for b in range(len(use))] for n in ("E16.1", "E16.2")}
    old = {n: [{k: z[k][:, c161.RULES.index(e163.RULE)] for k in ("healthy", "faulty")} for z in v] for n, v in old.items()}
    su, layer = np.array([b[0].split(".")[0] for b in use]), [b[0] for b in use]
    stages = [s for s in STAGES if s in set(su)]
    W, tw, ck = e17.resamples(su, e.n_boot, [e.seed_base, 12, 0]), np.array([J["tiles"][n] / layer.count(n) for n in layer]), np.array([J["checks"][s] for s in stages], float)
    for ci, (run, j, name, _, _) in enumerate(e163.CASES):
        for width in WIDTHS:
            for ti, t in enumerate(c161.E161Config().t):
                h, D = [], []
                for z, o in zip(R, old[run]):
                    f = band.shrunk(z["ms"][ci, ti]) / band.shrunk(z["first"][ci]) * inverse(width, z["ms"][ci, ti], z["first"][ci], z["law"][ti])
                    h.append((o["healthy"][j, ti] * f[:, None, :] > 1.0).mean())
                    D.append((o["faulty"][j, ti] * f[np.arange(len(f)), z["group"]][:, None, None] > 1.0).mean(axis=(0, 1))[e163.HARM].mean())
                h, D = np.array(h), np.array(D)
                V[run, name, width, ti] = np.stack([(W * h)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1) @ (ck / ck.sum())
                a, b = e17.interval(V[run, name, width, ti], e.level), e17.interval((W @ (tw * D)) / (W @ tw), e.level)
                rows.append({"run": run, "condition": name, "width": width, "t_rel": t, **dict(zip(("windows_reported", "lo", "hi"), a)), **dict(zip(("nine_tiles", "nine_lo", "nine_hi"), b))})
    log.info("changed conditions: %d cases", len(e163.CASES))
    return rows, V


def reference(path, value, **keys):
    with open(path, encoding="utf-8") as fh:
        return {tuple(r[k] for k in keys["by"]): float(r[value]) for r in csv.DictReader(fh) if all(r[k] == v for k, v in keys["only"].items())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.7")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = E177Config()
    if args.smoke:
        e = dataclasses.replace(e, n_boot=100)
    runs = {k: ROOT / v for k, v in (("E17", E17_RUN), ("E17.2", E172_RUN), ("E17.3", E173_RUN), ("E17.6", E176_RUN), ("E16.1", E161_RUN), ("E16.2", E162_RUN), ("E16.3", E163_RUN))}
    e17c, e15, e14 = plan17(runs["E17"])
    h0 = net14.file_hashes(base_inputs(("E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py", "E17.7/E17_7_protocol.md", "E17.7/independent/e177_check.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py",
                                        "E14.2/E14_2_config.py", "E16.1/E16_1_config.py", "E16.3/E16_3_computed_width.py", "E16.3/E16_3_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py"))
                           + [runs["E17"] / "limits.csv", runs["E17.3"] / "nine.csv", runs["E17.6"] / "rates.csv", runs["E16.3"] / "rates.csv", runs["E16.3"] / "detection.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.7: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_7": dataclasses.asdict(e), "runs": {k: v.name for k, v in runs.items()}, "widths": WIDTHS, "when": WHEN, "faults": FAULTS, "claims": CLAIMS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(WIDTHS)} widths, {len(FAULTS)} faults, {len(e.t)} ages, {len(e163.CASES)} changed conditions")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    out, V = network(runs, e, E172Config(), e17c, e15, J, log)
    rows_c, C = conditions(runs, e, J, log)
    gap = lambda a, b: max(abs(a[k] - b[k]) for k in a)  # noqa: E731
    a = {(str(r["t_rel"]), {"law": "probe_law", "measured": "probe_measured"}[r["width"]], r["part"]): r["windows_reported"] for r in out["rates"] if r["width"] != MAIN and r["tiles"] == "all"}
    b = {(str(r["t_rel"]), {"law": "probe_law", "measured": "probe_measured"}[r["width"]], r["fault_present"]): r["matched_tiles"] for r in out["nine"] if r["width"] != MAIN}
    c = {(r["run"], r["condition"], r["width"], str(r["t_rel"])): r["windows_reported"] for r in rows_c if r["width"] != MAIN}
    log.info("R0: law and measured against the tables of E17.6, E17.3 and E16.3, largest differences %.1e, %.1e, %.1e",
             gap(a, reference(runs["E17.6"] / "rates.csv", "windows_reported", by=("t_rel", "rule", "part"), only={"chips": "all", "limits": "full"})),
             gap(b, reference(runs["E17.3"] / "nine.csv", "nine_tiles", by=("t_rel", "rule", "fault_present"), only={"limits": "matched"})),
             gap(c, reference(runs["E16.3"] / "rates.csv", "windows_reported", by=("run", "condition", "width", "t_rel"), only={"part": "network"})))
    tp, last, tc = e.t.index(e.t_primary), len(e.t) - 1, c161.E161Config().t.index(e.t_primary)
    claims = [(f"nine faults present before the renewal, median minus law, t/t0 = {e.t_primary:g}", V["nine", MAIN, "before", tp] - V["nine", "law", "before", tp]),
              ("the same, median minus measured", V["nine", MAIN, "before", tp] - V["nine", "measured", "before", tp]),
              (f"windows of healthy groups reported over the network, median minus law, t/t0 = {e.t[-1]:g}", V["healthy", MAIN, last] - V["healthy", "law", last])] \
        + [(f"the same under {n}, t/t0 = {e.t_primary:g}", C[r, n, MAIN, tc] - C[r, n, "law", tc]) for r, n in CLAIMS]
    p, prim = [e17.p_value(v) for _, v in claims], []
    for i, ((what, v), x, h) in enumerate(zip(claims, p, net14.holm(p))):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": f"P{i + 1}", "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": x, "p_holm": h})
    for name, x in {**out, "conditions": rows_c, "primary": prim}.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    for r in out["rates"]:
        if r["part"] == "network":
            log.info("%s, %s tiles, t/t0 %g: healthy windows reported over the network %.4f (%.4f to %.4f)", r["width"], r["tiles"], r["t_rel"], r["windows_reported"], r["lo"], r["hi"])
    for r in out["nine"]:
        log.info("%s, fault %s the renewal, t/t0 %g: nine faults %.4f (%.4f to %.4f)", r["width"], r["fault_present"], r["t_rel"], r["matched_tiles"], r["lo"], r["hi"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
