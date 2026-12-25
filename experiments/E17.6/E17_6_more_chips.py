#!/usr/bin/env python3
"""E17.6: the rules of E17.2 on eight more chips, 976 arrays in all, with the limits of E17 and with limits set at half the share.

Run from the project root:

    python experiments/E17.6/E17_6_more_chips.py              (full run)
    python experiments/E17.6/E17_6_more_chips.py --smoke      (pipeline check: one chip, 200 replicates)
    python experiments/E17.6/E17_6_more_chips.py --resume results/E17.6/<runstamp>

Needs the runs of E17 (partial/, records/) and E17.2 (records/). Outputs per run: results/E17.6/<runstamp>/{config.json, rates.csv,
nine.csv, detection.csv, spread.csv, groups.csv, accuracy.csv, primary.csv, partial/chip_*.npz, records/tile_*.npz},
logs/E17.6/E17.6_<runstamp>.log.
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
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
from E17_2_config import RULES, E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E17_6_config import CHIPS, E172_RUN, E17_RUN, FIRST_CHIP, SETS, SHARES, E176Config  # noqa: E402

EXP, MAIN = "E17.6", "probe_law"
SAME = lambda a, b: a.shape == b.shape and np.allclose(a, b, rtol=1e-12, atol=0.0)   # noqa: E731
AXIS = {"healthy": 2, "faulty": 2, "ms": 2, "rho": 3, "group": 0}                 # axis of the chips in a record of a tile


def tables(run_dir, run17, run172, e, e17c, e15, J, log):
    use, W, rows = J["blocks"]["use"], {}, {k: [] for k in ("rates", "nine", "detection", "spread", "groups", "accuracy")}
    new = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in range(len(use))]
    first = [dict(np.load(run172 / "records" / f"tile_{b}.npz")) for b in range(len(use))]
    rec = {"new": new, "all": [{k: np.concatenate([a[k], b[k]], axis=x) for k, x in AXIS.items()} for a, b in zip(first, new)]}
    a, ui = [x[0] for x in ARMS].index(MAIN_ARM), {"none": e17.NAMES.index("none_shrunk"), "p1": e17.NAMES.index("p1_shrunk")}
    seen, T = {}, {}
    for share, alpha in SHARES.items():
        T[share] = e17.Tables(run17, dataclasses.replace(e17c, n_boot=e.n_boot, alpha_pair=alpha), e15, {"dev": J["blocks"]["dev"], "use": use}, J["tiles"], J["checks"])
        T[share].Wd, T[share].Wu = e17.resamples(T[share].sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T[share].su, e.n_boot, [e.seed_base, 11, 1])
    Tu = T["full"]
    put = lambda name, key, v, col: rows[name].append({**key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731
    for where in SETS:
        R = rec[where]
        for rule, off, width in RULES:
            o = band.OFFSETS.index(off)
            for ti, t in enumerate(e.t):
                H = [band.scaled(r["healthy"][o, ti], band.factor(width, o, r["ms"], r["rho"])[ti][:, None, :]) for r in R]
                X = [band.scaled(r["faulty"][o, ti], band.factor(width, o, r["ms"], r["rho"], r["group"])[ti][:, None, None]) for r in R]
                for share in SHARES:
                    L, key = T[share].limits(a, ui[off], "stage"), {"chips": where, "limits": share, "rule": rule, "t_rel": t}
                    st = Tu.by_stage(Tu.shares(H, L))
                    W[where, share, rule, ti] = st @ Tu.stage_w
                    for part, v in [(s, st[:, i]) for i, s in enumerate(Tu.stages)] + [("network", W[where, share, rule, ti])]:
                        put("rates", {**key, "part": part}, v, "windows_reported")
                    for fi, f in enumerate(band.FAULTS):
                        seen[where, share, rule, ti, f] = Tu.average(Tu.shares([x[:, :, fi] for x in X], L), "tiles")
                        put("detection", {**key, "fault": f}, seen[where, share, rule, ti, f], "tiles")
                    seen[where, share, rule, ti, "nine"] = np.mean([seen[where, share, rule, ti, f] for f in band.HARM], axis=0)
                    put("nine", key, seen[where, share, rule, ti, "nine"], "nine_tiles")
                    if rule in ("zero_t0", "probe_t0", MAIN):                          # how evenly the groups and tiles report
                        q = [(h[..., 0] > L[0, b, 0]) | (h[..., 1] > L[0, b, 1]) for b, h in enumerate(H)]
                        g = np.sort(np.concatenate([x.mean(axis=1).ravel() for x in q]))[::-1]
                        per = lambda z: float(np.array([z[Tu.su == s].mean() for s in Tu.stages]) @ Tu.stage_w)  # noqa: E731
                        rows["groups"].append({**key, "groups": g.size, "never": float((g == 0).mean()), "reports_from_top_tenth": float(g[:round(g.size / 10)].sum() / g.sum()),
                                               "tile_window": per(np.array([x.any(axis=2).mean() for x in q])),
                                               "tile_window_if_independent": per(np.array([1.0 - (1.0 - x.mean()) ** x.shape[2] for x in q]))})
                m = np.stack([(np.sqrt(r["ms"][o].mean(axis=-1))[ti] / np.sqrt(r["ms"][o].mean(axis=-1))[0] / r["rho"][o, 1, ti]).mean() for r in R])
                if width == "law":
                    seen[where, "spread", o, ti] = (m * Tu.Wu).sum(axis=1) / Tu.Wu.sum(axis=1)
                    put("spread", {"chips": where, "centre": "probe" if o else "zero", "t_rel": t}, seen[where, "spread", o, ti], "measured_over_law")
        log.info("tables: %s chips", where)
    y = band._D.T["y"][band._D.images["use"][1]]
    ok = {c: np.array([(np.load(d / "partial" / f"chip_{c}.npz")[f"pred_{ti}"] == y).mean() for ti in range(len(e.t))])
          for d, chips in ((run172, range(FIRST_CHIP - CHIPS, FIRST_CHIP)), (run_dir, range(FIRST_CHIP, FIRST_CHIP + rec["new"][0]["group"].size))) for c in chips}
    for where in SETS:
        v = np.stack([x for c, x in ok.items() if where == "all" or c >= FIRST_CHIP])
        rows["accuracy"] += [{"chips": where, "t_rel": t, "accuracy": float(v[:, ti].mean()), "lowest_chip": float(v[:, ti].min()), "highest_chip": float(v[:, ti].max())} for ti, t in enumerate(e.t)]
    tp, last = e.t.index(e.t_primary), len(e.t) - 1
    claims = [("P1", f"windows of healthy groups reported over the network, chips 16 to 23, {MAIN}, limits at half the share, minus 0.01, t/t0 = {e.t[-1]:g}", W["new", "half", MAIN, last] - 0.01),
              ("P2", f"the same with the limits of E17, zero_t0 minus {MAIN}, t/t0 = {e.t[-1]:g}", W["new", "full", "zero_t0", last] - W["new", "full", MAIN, last]),
              ("P3", f"nine faults, {MAIN}, limits at half the share minus those of E17, t/t0 = {e.t_primary:g}", seen["new", "half", MAIN, tp, "nine"] - seen["new", "full", MAIN, tp, "nine"]),
              ("P4", f"measured spread over that of the law, probe, minus 1, t/t0 = {e.t_primary:g}", seen["new", "spread", 1, tp] - 1.0)]
    p, prim = [e17.p_value(v) for _, _, v in claims], []
    for (pid, what, v), x, h in zip(claims, p, net14.holm(p)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": x, "p_holm": h})
    for name, x in {**rows, "primary": prim}.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows, prim


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.6")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17, run172 = E176Config(), ROOT / E17_RUN, ROOT / E172_RUN
    e17c, e15, e14 = plan17(run17)
    e2 = dataclasses.replace(E172Config(), first_chip=FIRST_CHIP, chips=1 if args.smoke else CHIPS)
    if args.smoke:
        e = dataclasses.replace(e, n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E17.6/E17_6_more_chips.py", "E17.6/E17_6_config.py", "E17.6/E17_6_protocol.md", "E17.6/independent/e176_check.py",
                                        "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py",
                                        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py"))
                           + [run17 / "limits.csv", run172 / "config.json", run172 / "rates.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.6: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_6": dataclasses.asdict(e), "e17_2": dataclasses.asdict(e2), "e17_run": run17.name, "e17_2_run": run172.name, "rules": RULES,
                                  "faults": band.FAULTS, "shares": SHARES, "sets": SETS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(RULES)} rules, {len(band.FAULTS)} faults, {len(e.t)} ages, chips {e2.first_chip} to {e2.first_chip + e2.chips - 1}")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = [tuple(b) for b in J["blocks"]["use"]]
    band._D = e17.Design(e17c, e14, e15)
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e.t))
    band._LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("network and law ready (%.0f s)", time.perf_counter() - t0)
    common = (use, e2, e17c, e15, e14, run17, run_dir)
    pooled([("chip", e2.first_chip + d) + common for d in range(e2.chips)], e, log, t0, band.worker)
    pooled([("tile", b) + common for b in range(len(use))], e, log, t0, band.worker)
    old, again = np.load(run172 / "records" / "tile_0.npz"), band.array_job(0, use, dataclasses.replace(e2, first_chip=FIRST_CHIP - CHIPS, chips=1), e17c, e15, e14, run17, run172)
    log.info("R0: tile 0 on chip %d equals the record of E17.2: %s", FIRST_CHIP - CHIPS, all(SAME(v, np.take(old[k], [0], axis=AXIS[k])) for k, v in again.items()))
    again, old = band.array_job(0, use, e2, e17c, e15, e14, run17, run_dir), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(SAME(v, old[k_]) for k_, v in again.items()))
    rows, prim = tables(run_dir, run17, run172, e, e17c, e15, J, log)
    for r in rows["rates"]:
        if r["part"] == "network" and r["rule"] in (MAIN, "zero_t0", "probe_measured"):
            log.info("%s chips, limits %s, %s, t/t0 %g: healthy windows reported over the network %.4f (%.4f to %.4f)", r["chips"], r["limits"], r["rule"], r["t_rel"], r["windows_reported"], r["lo"], r["hi"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
