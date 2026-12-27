#!/usr/bin/env python3
"""E17.8: a fault that reaches every group of a tile, with the width of the band from the variance law, from the median over the
groups, from both, from the group itself and from other chips; and the comparison of the median with the law at a renewal.

Run from the project root:

    python experiments/E17.8/E17_8_shared_converter.py              (full run)
    python experiments/E17.8/E17_8_shared_converter.py --smoke      (pipeline check: eight tiles, one age)
    python experiments/E17.8/E17_8_shared_converter.py --resume results/E17.8/<runstamp>

Needs the runs that E17.7 names, with their records and input codes. Outputs per run: results/E17.8/<runstamp>/{config.json, references.csv,
detection.csv, healthy.csv, groups.csv, renewal.csv, conditions.csv, primary.csv, records/*.npz}, logs/E17.8/E17.8_<runstamp>.log.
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
import E14_1_probe_rules as e141  # noqa: E402
from E14_2_config import FAULTS as FAULTS_3, E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
import E16_1_config as c161  # noqa: E402
import E16_3_computed_width as e163  # noqa: E402
from E17_config import MAIN_ARM, STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_3_fault_before_renewal as e173  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E17_8_config import BITS, CASES, E17_7_RUN, LIMITS, MEANS, WHEN, WIDTHS, E178Config  # noqa: E402

EXP, O, P1, E2, T3 = "E17.8", band.OFFSETS.index("p1"), band.OI[1], E172Config(), (1e2, 1e4, 1e6)      # T3: ages of E17.3


# ---------------------------------------------------------------------------
# one tile
# ---------------------------------------------------------------------------

def residual(A, y, cd, ck, case, j1):
    """Checksum output minus group sum of every group, with the fault in the converter that serves the columns of the case. y: outputs of the
    data columns before the conversion; cd, ck: codes without the fault."""
    where, f = case
    if where == "checksum":
        b, v = map(int, f.split("_")[1:])
        u = ck & 1023
        u = (u | (1 << b)) if v else (u & ~(1 << b))
        ck = np.where(u > 511, u - 1024, u)
    else:
        cols = np.arange(A.C) if where == "tile" else np.arange(A.K) * A.m + j1
        c, cd = cd[:, cols], cd.copy()
        if f.startswith("adc_"):
            c = e141.stuck_code(c, *map(int, f.split("_")[1:]))
        elif f == "data_dead":
            c = np.zeros_like(c)
        else:
            z = y[:, cols] + int(f.split("_")[1]) * A.q if f.startswith("offset_") else y[:, cols] * (1.0 - int(f.split("_")[1]) / 100.0)
            c = e141.codes(z, A.q, A.e.adc_bits_data)
        cd[:, cols] = c
    return ck * (A.q * A.stp) - A.lam * A.q * cd.reshape(len(cd), A.K, A.m).sum(axis=2)


def level(q, L):
    """Largest window sum over its limit; proportional to 1/width."""
    return np.maximum(q[..., 0] / L[0], np.sqrt(q[..., 1] / L[1]))


def tile_job(bi, blocks, e, e17c, e15, e14, run17, run172, lim):
    """For every age, chip and case the windows of every group over their limits with the width of t0, for a fault after and before the renewal,
    and the mean squares of the test inferences of a renewal with the fault."""
    Wb, Xd = band.tile(bi, blocks, run17, e15, e14)
    K, nw, L = Wb.shape[1] // e14.m, e15.eval_runs[0] * e15.eval_runs[1] // e15.window, lim[blocks[bi][0].split(".")[0]]
    old, seed = np.load(run172 / "records" / f"tile_{bi}.npz"), e17c.seed_base
    W, ms = np.zeros((2, len(e.t), E2.chips, nw, len(CASES), K), np.float32), np.zeros((len(e.t), E2.chips, len(CASES), K))
    for d in range(E2.chips):
        c = E2.first_chip + d
        P = np.load(run172 / "partial" / f"chip_{c}.npz")
        A = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([seed, 1, 1, bi, c]))
        j1 = e142m.sites(bi, c, A.R, K, A.m, dataclasses.replace(E151Config(), seed_base=seed), dataclasses.replace(E142Config(), seed_base=seed))["j1"]
        s0 = band.shrunk(old["ms"][O, 0, d])
        for ti, t in enumerate(e.t):
            i2 = E2.t.index(t)
            A.rng = np.random.default_rng(np.random.SeedSequence([seed, 2, 1, bi, c, e17c.t.index(t)]))
            Xs, X = P[f"store_{i2}_{bi}"] / 255.0, P[f"use_{i2}_{bi}"] / 255.0
            k, states = e173.renewal(A, t / 2.0, Xs, e15.n_learn, E2.corr)
            reads = [(Z, S, *A.healthy(Z, S, False)[2:4]) for Z, S in zip((A.p[None], Xs[e15.n_learn:], X), states + [A.read(t)])]
            reads = [(Z @ (S["Rp"] - S["Rn"])[:, :A.C], cd, ck, (Z.sum(axis=1) / A.p.sum())[:, None]) for Z, S, cd, ck in reads]
            for ci, case in enumerate(CASES):
                probe, test, use = [residual(A, y, cd, ck, case, j1) for y, cd, ck, _ in reads]
                ms[ti, d, ci] = ((test - reads[1][3] * probe[0]) ** 2).mean(axis=0)
                for v, centre in enumerate((k["P"], probe[0])):
                    W[v, ti, d, :, ci] = level(e17.three((use - reads[2][3] * centre) / s0, e15.window), L)
    return {"windows": W, "ms": ms}


def worker(arg):
    i, run_dir = arg[0], arg[-1]
    out = run_dir / "records" / f"tile_{i}.npz"
    if out.exists():
        return f"tile_{i}", 0.0
    t0 = time.perf_counter()
    rec = tile_job(*arg[:-1])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"tile_{i}", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def inverse(width, ms, ms0, rho, ref):
    """Width of t0 over the width in use, per chip and group; ref: what the chips 16 to 23 gave for the stage and age."""
    if width in ("t0", "table"):
        return np.full(ms.shape, 1.0 if width == "t0" else 1.0 / ref["typical"])
    if width in ("capped", "capped_table"):
        return np.maximum(e177.inverse("median", ms, ms0, rho), e177.inverse("law", ms, ms0, rho) / ref["cap"] if width == "capped" else 1.0 / ref["most"])
    return e177.inverse(width, ms, ms0, rho)


def excess(ms, ms0, rho):
    """Growth of the spread, median over the groups, over that of the law; per chip."""
    return np.median(np.sqrt(ms / ms0), axis=-1) / rho


def above(x, limits):
    """Share of the values above each of the limits."""
    x = np.sort(x, axis=None)
    return 1.0 - np.searchsorted(x, limits, side="right") / x.size


def by_checks(W, su, stages, ck, v):
    """Mean over the network, per replicate: tiles alike within a stage, stages by their group checks per image."""
    return np.stack([(W * v)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1) @ (ck / ck.sum())


def network(run_dir, runs, e, use, ids, J, lim, refs):
    """Chips 8 to 15: windows without a fault, and those of the groups that a fault reaches."""
    su, layer = np.array([use[b][0].split(".")[0] for b in ids]), [use[b][0] for b in ids]
    stages, tw = [s for s in STAGES if s in set(su)], np.array([J["tiles"][n] / layer.count(n) for n in layer])
    ck, W = np.array([J["checks"][s] for s in stages], float), e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    old, new = [[dict(np.load(d / "records" / f"tile_{b}.npz")) for b in ids] for d in (runs["E17.2"], run_dir)]
    by_tiles = lambda v: (W * tw @ v) / (W @ tw)  # noqa: E731
    val = lambda name, v: dict(zip((name, f"{name}_lo", f"{name}_hi"), e17.interval(v, e.level)))  # noqa: E731
    out, V, units = {k: [] for k in ("detection", "healthy", "groups", "renewal")}, {}, {"group": lambda x: x, "tile": lambda x: x.max(axis=2)}
    for ti, t in enumerate(e.t):
        i2 = E2.t.index(t)
        ms, ms0, rho, group = [r["ms"][O, i2] for r in old], [r["ms"][O, 0] for r in old], [r["rho"][O, 1, i2] for r in old], [r["group"] for r in old]
        H = [level(r["healthy"][O, i2].astype(float), lim[s]) for r, s in zip(old, su)]                                     # chips x windows x groups
        ref = [refs[s, t] for s in su]
        for width in WIDTHS:
            key = {"width": width, "t_rel": t}
            h = [x * inverse(width, *m)[:, None] for x, *m in zip(H, ms, ms0, rho, ref)]
            fac = {k: np.ones((e.n_boot + 1, len(ids))) for k in LIMITS}              # per stage and replicate, on both limits: 1 % of the healthy windows
            for name, unit in (("matched", "group"), ("matched_tile", "tile")):
                for s in stages:
                    i = np.nonzero(su == s)[0]
                    v = [units[unit](h[b]).ravel() for b in i]
                    fac[name][:, i] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, i)]), W, 1.0 - e.alpha_window)[:, None]
            # (replicates, tiles) for every kind of limits; a tile reports a window if one of its groups does
            share = lambda x, unit: {k: np.stack([above(units[unit](v), f[:, b]) for b, v in enumerate(x)], axis=1) for k, f in fac.items()}  # noqa: E731,B023
            for unit in units:
                for lim_, v in share(h, unit).items():
                    V["healthy", width, unit, lim_, ti] = by_checks(W, su, stages, ck, v)
            for lim_ in LIMITS:
                out["healthy"].append({**key, "limits": lim_, **val("group_windows", V["healthy", width, "group", lim_, ti]), **val("tile_windows", V["healthy", width, "tile", lim_, ti])})
            for vi, when in enumerate(WHEN):
                S = {}
                for ci, case in enumerate(CASES):
                    x = [r["windows"][vi, ti, :, :, ci] * inverse(width, m if when == "after" else r["ms"][ti, :, ci], m0, q, f)[:, None] for r, m, m0, q, f in zip(new, ms, ms0, rho, ref)]
                    S |= {(case, unit): share(x, unit) for unit in units}
                for where, name, faults in [(w, f, (f,)) for w, f in CASES] + list(MEANS):
                    for lim_ in LIMITS:
                        row = {**key, "columns": where, "fault": name, "fault_present": when, "limits": lim_}
                        for unit in units:
                            v = np.mean([S[(where, f), unit][lim_] for f in faults], axis=0)
                            V[width, where, name, when, unit, lim_, ti] = (W * tw * v).sum(axis=1) / (W * tw).sum(axis=1)
                            row.update(val(f"{unit}_windows", V[width, where, name, when, unit, lim_, ti]))
                        out["detection"].append(row)
            # the fault before the renewal in 1 to K groups of a tile, group by group from the site of E17.2 on
            for where in ("across", "tile"):
                for K in sorted({m.shape[1] for m in ms}):
                    has = np.array([m.shape[1] == K for m in ms])
                    for n in range(1, K + 1):
                        y = np.zeros((e.n_boot + 1, len(ids)))
                        for f in BITS:
                            ci = CASES.index((where, f))
                            for b in np.nonzero(has)[0]:
                                on = (np.arange(K)[None] - group[b][:, None]) % K < n                                    # chips x groups
                                iv = inverse(width, np.where(on, new[b]["ms"][ti, :, ci], ms[b]), ms0[b], rho[b], ref[b])
                                x = (new[b]["windows"][1, ti, :, :, ci] * iv[:, None]).transpose(0, 2, 1)[on]
                                y[:, b] += above(x, fac["matched"][:, b]) / len(BITS)
                        w = W * tw * has
                        V["groups", width, where, n == K, K, ti] = (w * y).sum(axis=1)[0] / (W[0] * tw).sum()
                        out["groups"].append({**key, "columns": where, "groups_of_the_tile": K, "groups_with_the_fault": n, **val("group_windows", (w * y).sum(axis=1) / w.sum(axis=1))})
        # the comparison at the renewal: median of the measured growth above cap times the law, or above what other chips showed
        for against, flag in (("law", lambda x, m0, q, r: excess(x, m0, q) > r["cap"]), ("table", lambda x, m0, q, r: excess(x, m0, 1.0) > r["most"])):
            key = {"t_rel": t, "against": against}
            for where, name, m in [("none", "none", ms)] + [(w, f, [r["ms"][ti, :, ci] for r in new]) for ci, (w, f) in enumerate(CASES)]:
                V["renewal", against, where, name, ti] = by_tiles(np.array([flag(*x).mean() for x in zip(m, ms0, rho, ref)]))
                out["renewal"].append({**key, "columns": where, "fault": name, **val("tiles_reported", V["renewal", against, where, name, ti])})
            for where, name, faults in MEANS:
                out["renewal"].append({**key, "columns": where, "fault": name, **val("tiles_reported", np.mean([V["renewal", against, where, f, ti] for f in faults], axis=0))})
    return out, V


def conditions(runs, e, use, J, refs):
    """The changed conditions of E16.3 with every width, limits of E17: healthy windows, the nine faults in one column, new after the renewal, and
    the renewals at which the median exceeds cap times the law."""
    su, layer = np.array([b[0].split(".")[0] for b in use]), [b[0] for b in use]
    stages, tw = [s for s in STAGES if s in set(su)], np.array([J["tiles"][n] / layer.count(n) for n in layer])
    W, ck, rows = e17.resamples(su, e.n_boot, [e.seed_base, 12, 0]), np.array([J["checks"][s] for s in stages], float), []
    R = [dict(np.load(runs["E16.3"] / "records" / f"tile_{b}.npz")) for b in range(len(use))]
    old = {n: [np.load(runs[n] / "records" / f"tile_{b}.npz") for b in range(len(use))] for n in ("E16.1", "E16.2")}
    old = {n: [{k: z[k][:, c161.RULES.index(e163.RULE)] for k in ("healthy", "faulty")} for z in v] for n, v in old.items()}
    val = lambda name, v: dict(zip((name, f"{name}_lo", f"{name}_hi"), e17.interval(v, e.level)))  # noqa: E731
    for ci, (run, j, name, _, _) in enumerate(e163.CASES):
        for ti, t in enumerate(c161.E161Config().t):
            for width in WIDTHS if t in T3 else [w for w in WIDTHS if w[-5:] != "table"]:
                h, D, x = [], [], []
                for z, o, s in zip(R, old[run], su):
                    m, r = (z["ms"][ci, ti], z["first"][ci], z["law"][ti]), refs[s, t if t in T3 else T3[0]]
                    f = band.shrunk(m[0]) / band.shrunk(m[1]) * inverse(width, *m, r)
                    h.append((o["healthy"][j, ti] * f[:, None, :] > 1.0).mean())
                    D.append((o["faulty"][j, ti] * f[np.arange(len(f)), z["group"]][:, None, None] > 1.0).mean(axis=(0, 1))[e163.HARM].mean())
                    x.append((excess(*m) > r["cap"]).mean())
                rows.append({"run": run, "condition": name, "t_rel": t, "width": width, **val("windows_reported", by_checks(W, su, stages, ck, np.array(h))),
                             **val("nine_tiles", (W @ (tw * np.array(D))) / (W @ tw)), **val("tiles_reported_at_the_renewal", (W @ (tw * np.array(x))) / (W @ tw))})
    return rows


def references(runs, e, use):
    """(stage, age) -> from the renewals of the chips 16 to 23 (E17.6), without a fault: cap, what the median of the measured growth over the law
    exceeds in the share alpha_cap of them (the three ages together); typical and most, the median and the same share of the growth at the age."""
    x, top = {}, lambda v: float(np.quantile(np.concatenate(v), 1.0 - e.alpha_cap, method="inverted_cdf"))  # noqa: E731
    for b, u in enumerate(use):
        r = np.load(runs["E17.6"] / "records" / f"tile_{b}.npz")
        for t in T3:
            i = E2.t.index(t)
            for k, q in ((t, 1.0), ("law", r["rho"][O, 1, i])):
                x.setdefault((u[0].split(".")[0], k), []).append(excess(r["ms"][O, i], r["ms"][O, 0], q))
    return {(s, t): {"cap": top(x[s, "law"]), "typical": float(np.median(np.concatenate(v))), "most": top(v)} for (s, t), v in x.items() if t != "law"}


def against_e173(run_dir, runs, e, use, ids, lim):
    """One group with the fault, the case of E17.3: largest difference of the windows and of the mean squares."""
    a = b = 0.0
    for i in ids:
        z, x, o, L = np.load(run_dir / "records" / f"tile_{i}.npz"), np.load(runs["E17.3"] / "records" / f"tile_{i}.npz"), np.load(runs["E17.2"] / "records" / f"tile_{i}.npz"), lim[use[i][0].split(".")[0]]
        g, d = o["group"], np.arange(len(o["group"]))
        for ti, t in enumerate(e.t):
            for ci, (where, f) in enumerate(CASES):
                if where != "tile":
                    fi, w = FAULTS_3.index(f), z["windows"][:, ti, d, :, ci, g].transpose(1, 0, 2)
                    a = max(a, float(np.abs(w - level(x["faulty"][1:, T3.index(t), :, :, fi], L)).max()))
                    b = max(b, float(np.abs(z["ms"][ti, d, ci, g] / x["ms"][T3.index(t), d, fi, g] - 1.0).max()))
    return a, b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.8")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, r7 = E178Config(), ROOT / E17_7_RUN
    runs = {k: ROOT / "results" / k / v for k, v in json.loads((r7 / "config.json").read_text(encoding="utf-8"))["plan"]["runs"].items()}
    e17c, e15, e14 = plan17(runs["E17"])
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = [tuple(b) for b in J["blocks"]["use"]]
    ids = list(range(len(use)))
    if args.smoke:
        first = {}
        for i, b in enumerate(use):
            first.setdefault(b[0].split(".")[0], []).append(i)
        ids, e = sorted(i for v in first.values() for i in v[:2]), dataclasses.replace(e, seed_base=20261349, t=(1e4,), n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E17.8/E17_8_shared_converter.py", "E17.8/E17_8_config.py", "E17.8/E17_8_protocol.md", "E17.8/independent/e178_check.py", "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py",
                                        "E17.3/E17_3_fault_before_renewal.py", "E17.3/E17_3_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E16.1/E16_1_config.py", "E16.3/E16_3_computed_width.py",
                                        "E16.3/E16_3_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E9/E9_config.py"))
                           + [runs["E17"] / "limits.csv", r7 / "config.json", r7 / "conditions.csv", r7 / "detection.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E17.8: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_8": dataclasses.asdict(e), "runs": {**{k: v.name for k, v in runs.items()}, "E17.7": r7.name}, "cases": CASES, "means": MEANS, "widths": WIDTHS, "limits": LIMITS, "when": WHEN, "tiles": ids, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CASES)} faults of a shared converter, {len(WIDTHS)} widths, {len(e.t)} ages, arrays of E17.2")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    band._D = e17.Design(e17c, e14, e15)
    with open(runs["E17"] / "limits.csv", newline="", encoding="utf-8") as fh:
        lim = {r["stage"]: (float(r["running_sum"]), float(r["sum_of_squares"])) for r in csv.DictReader(fh) if (r["arm"], r["rule"], r["limits"]) == (MAIN_ARM, "p1_shrunk", "stage")}
    refs = references(runs, e, use)
    net14.write_csv(run_dir / "references.csv", [{"stage": s, "t_rel": t, **r} for (s, t), r in refs.items()])
    log.info("network ready (%.0f s); cap of the median over the law per stage: %s", time.perf_counter() - t0, ", ".join(f"{s} {r['cap']:.4f}" for (s, t), r in refs.items() if t == e.t_primary))
    common = (use, e, e17c, e15, e14, runs["E17"], runs["E17.2"], lim)
    pooled([(b, *common, run_dir) for b in ids], e, log, t0, worker)
    log.info("R0: one group with the fault against the records of E17.3, largest difference of a window %.1e, of a mean square %.1e", *against_e173(run_dir, runs, e, use, ids, lim))
    again, kept = tile_job(ids[0], *common), np.load(run_dir / "records" / f"tile_{ids[0]}.npz")
    log.info("R2: first tile computed again, every record equal: %s", all(np.array_equal(v, kept[k_]) for k_, v in again.items()))
    out, V = network(run_dir, runs, e, use, ids, J, lim, refs)
    log.info("R0: the fault in every group of a tile in groups.csv against detection.csv, largest difference %.1e",
             max(abs(sum(v for k_, v in V.items() if k_[0] == "groups" and k_[1:4] == (w, c, True) and k_[5] == ti) - V[w, c, "bits", "before", "group", "matched", ti][0]) for w in WIDTHS for c in ("across", "tile") for ti in range(len(e.t))))
    out["conditions"] = conditions(runs, e, use, J, refs)
    with open(r7 / "conditions.csv", newline="", encoding="utf-8") as fh:
        ref = {(r["run"], r["condition"], r["width"], float(r["t_rel"])): (float(r["windows_reported"]), float(r["nine_tiles"])) for r in csv.DictReader(fh)}
    log.info("R0: changed conditions with law, median and measured against E17.7, largest difference %.1e",
             max(max(abs(r["windows_reported"] - ref[k_][0]), abs(r["nine_tiles"] - ref[k_][1])) for r in out["conditions"] if r["width"] in ("law", "median", "measured") for k_ in [(r["run"], r["condition"], r["width"], float(r["t_rel"]))]))
    i, at = e.t.index(e.t_primary), f"t/t0 = {e.t_primary:g}"
    N = lambda width, where, when: V[width, where, "bits", when, "group", "matched", i]  # noqa: E731
    claims = [(f"converter of one column of every group, eight bits, fault before the renewal, law minus median, {at}", N("law", "across", "before") - N("median", "across", "before")),
              ("converter of all data columns, the same", N("law", "tile", "before") - N("median", "tile", "before")),
              ("converter of all checksum columns, four bits, the same", N("law", "checksum", "before") - N("median", "checksum", "before")),
              ("converter of one column of every group, eight bits, capped minus median, the same", N("capped", "across", "before") - N("median", "across", "before")),
              (f"the same converter, law, fault before minus after the renewal, {at}", N("law", "across", "before") - N("law", "across", "after"))]
    p, prim = [e17.p_value(np.round(v, 9)) for _, v in claims], []
    for n, ((what, v), x, h) in enumerate(zip(claims, p, net14.holm(p))):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": f"P{n + 1}", "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": x, "p_holm": h})
    for name, x in {**out, "primary": prim}.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    for r in out["healthy"]:
        if r["t_rel"] == e.t_primary:
            log.info("%s, limits %s: healthy windows reported per group %.4f, per tile %.4f", r["width"], r["limits"], r["group_windows"], r["tile_windows"])
    names = {"across": "a converter of one column of every group", "tile": "a converter of all data columns", "checksum": "a converter of all checksum columns", "none": "no fault"}
    for r in out["detection"]:
        if r["fault"] == "bits" and r["t_rel"] == e.t_primary and r["limits"] == "matched":
            log.info("%s, %s, fault %s the renewal: windows reported per group %.4f (%.4f to %.4f), per tile %.4f", r["width"], names[r["columns"]], r["fault_present"], r["group_windows"], r["group_windows_lo"], r["group_windows_hi"], r["tile_windows"])
    for r in out["renewal"]:
        if r["fault"] in ("none", "bits") and r["t_rel"] == e.t_primary:
            log.info("comparison with the %s at the renewal, %s: tiles reported %.4f (%.4f to %.4f)", r["against"], names[r["columns"]], r["tiles_reported"], r["tiles_reported_lo"], r["tiles_reported_hi"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
