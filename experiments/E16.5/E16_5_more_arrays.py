#!/usr/bin/env python3
"""E16.5: under which departures of arrays, converters, temperature and images the share of reported healthy windows stays at 1 %: 61 tiles on
nine further chips at four ages, limits of E17 and at half and a quarter of their share, and law and limits of the changed devices.

Run from the project root:

    python experiments/E16.5/E16_5_more_arrays.py              (full run)
    python experiments/E16.5/E16_5_more_arrays.py --smoke      (pipeline check: two tiles per stage, two chips, two ages)
    python experiments/E16.5/E16_5_more_arrays.py --resume results/E16.5/<runstamp>

Needs the runs that E17.8 names, with their records and input codes. Outputs per run: results/E16.5/<runstamp>/{config.json, limits.csv, rates.csv,
kept.csv, arrays.csv, detection.csv, primary.csv, records/*.npz}, logs/E16.5/E16.5_<runstamp>.log. The inputs of the changed images are kept in partial/.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the stored input codes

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
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS, OFFSETS as ALL_OFFSETS  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E16_config import E16Config  # noqa: E402
import E16_1_config as c161  # noqa: E402
import E16_1_departures as e161  # noqa: E402
import E16_2_config as c162  # noqa: E402
import E16_2_conversion as e162  # noqa: E402
import E16_3_computed_width as e163  # noqa: E402
from E17_config import ARMS, MAIN_ARM, STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E16_5_config import CLAIMS, E17_8_RUN, OWN, OWN_WIDTHS, SHARES, WIDTHS, E165Config  # noqa: E402

EXP = "E16.5"
CASES = tuple(c for c in e163.CASES if (c[0], c[2]) != ("E16.2", "base"))                         # (run, position there, name, condition, changed images)
IMAGES = c161.IMAGES
OFFS = ("p1", "none")                                                                              # centre: probe, zero
OI = [ALL_OFFSETS.index(o) for o in OFFS]
UI = [e17.NAMES.index(f"{o}_shrunk") for o in OFFS]                                                # their rules in E17
ARM = [a[0] for a in ARMS].index(MAIN_ARM)
MAIN_SET = [(w, s) for w in WIDTHS for s in SHARES]
OWN_SET = [(w, f"{s}_own") for w in OWN_WIDTHS for s in SHARES]
SETTINGS = MAIN_SET + OWN_SET
MODELS_OWN = tuple(dict.fromkeys(OWN.values()))
NINE = [i for i, f in enumerate(FAULTS) if f.startswith("adc_") or f == "data_line_open"]
E161, E162 = c161.E161Config(), c162.E162Config()
_D = _LAWS = None


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def codes(c, runs):
    """Input codes of the tiles on chip c; the ages have the same order in both files."""
    return np.load(runs["E17"] / "partial" / f"use_{c}.npz" if c < 8 else runs["E17.2"] / "partial" / f"chip_{c}.npz")


def image_job(c, kind, use, e, e17c, e15):
    """Inputs of the tiles from chip c while the changed images run through it; one image all the time is one pass."""
    D, out = _D, {}
    idx = D.images["use"][1]
    pos = e17.positions(D, use, (E161.seed_base, 7, c), e15.eval_runs, len(idx))
    if kind == "repeat":
        idx, pos = idx[[c]], [np.column_stack([np.zeros(len(p), p.dtype), p[:, 1:]]) for p in pos]
    chip = e17.Chip(D, MODELS[D.e14.model], (e17c.seed_base, 9, 1, c))
    for t in e.t:
        ti = e17c.t.index(t)
        chip.at(max(t / 2.0, 1.0), 1 + 2 * ti)
        gain = chip.gains("probe")
        chip.at(t, 2 + 2 * ti)
        tap = e17.Tap(D, use, pos)
        for i in range(0, len(idx), D.e14.batch):
            tap.i0, tap.n = i, len(idx[i:i + D.e14.batch])
            chip.forward(e161.changed(D, kind, idx[i:i + D.e14.batch], E161.seed_base), gain, tap)
        out.update({f"{t:g}_{b}": x for b, x in enumerate(tap.X)})
    return out


def limit_job(i, block, model, e17c, e15, e14, run17):
    """E17's development arrays with another device model at t0: window sums of the healthy groups for both centres (centre, chip, window, group, sum)."""
    Wb, out = _D.V[block[0]][block[1]:block[1] + 128, block[2]:block[2] + block[3]], []
    Xp = np.load(run17 / "partial" / "design.npz")[f"dev{i}"] / 255.0
    for d in range(e17c.dev_chips):
        P = np.load(run17 / "partial" / f"dev_{d}.npz")
        A = e17.Array(Wb, Xp, MODELS[model], e15, e14, E9Config(), np.random.SeedSequence([e17c.seed_base, 1, 0, i, d]))
        A.rng = np.random.default_rng(np.random.SeedSequence([e17c.seed_base, 2, 0, i, d, 0]))
        X1, X2 = P[f"store_0_{i}"] / 255.0, P[f"use_0_{i}"] / 255.0
        k = e17.renewal(A, 1.0, X1[:e15.n_learn], X1[e15.n_learn:], ARMS[ARM][2])
        out.append(e17.healthy_stats(A, X2, A.read(1.0), k, e17.spreads(k, k), e15.window)[0][UI][..., :2])
    return {"cal": np.moveaxis(np.array(out), 0, 1).astype(np.float32)}


def inverse(width, ms, ms0, rho, cap):
    """Width of t0 over the width in use, chips x groups; ms, ms0: mean squares of the test inferences for the centre in use."""
    if width == "constant":
        return np.ones(ms.shape)
    if width == "capped":
        return np.maximum(e177.inverse("median", ms, ms0, rho), e177.inverse("law", ms, ms0, rho) / cap)
    return e177.inverse("law" if width == "law_own" else width, ms, ms0, rho)


def tile_job(bi, use, e, chips, cases, e17c, e15, e14, runs, run_dir, lim, caps):
    """For every case, age and chip: window sums of the healthy groups with the width of t0 for both centres; mean squares of the test inferences at
    the last renewal and at that of t0, before a change of temperature; share of the windows reported with every fault under every setting."""
    b = use[bi]
    Wb, Xd = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]], np.load(runs["E17"] / "partial" / "design.npz")[f"use{bi}"] / 255.0
    K, w, seed, T, stage = Wb.shape[1] // e14.m, e15.window, e17c.seed_base, e.t, b[0].split(".")[0]
    nw, n = e15.eval_runs[0] * e15.eval_runs[1] // w, (len(cases), len(T), len(chips))
    H, ms, ms0 = np.zeros(n + (nw, K, 2, 2), np.float16), np.zeros(n + (2, K)), np.zeros((len(cases), len(chips), 2, K))
    F, group = np.full(n + (len(SETTINGS), len(FAULTS)), np.nan, np.float32), np.zeros(len(chips), np.int32)
    rho, own = np.ones((len(T), len(chips))), np.ones((len(MODELS_OWN), len(T), len(chips)))
    r17, r172 = np.load(runs["E17.2"] / "records" / f"law_{bi}.npz")["rho17"][ARM, 1, 1], np.load(runs["E17.2"] / "records" / f"tile_{bi}.npz")["rho"][1, 1]
    A = e17.Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([seed, 1, 1, bi, 0]))
    i17 = [e17c.t.index(t) for t in T]
    laws = [band.Law(Wb.astype(np.float64), A.p, A.q, {k: v if k == "v" else v[i17] for k, v in _LAWS[m].items()}, T, e.law_draws, dataclasses.replace(e14, model=m), e15, E9Config(), (e.seed_base, 5, bi, mi)) for mi, m in enumerate(MODELS_OWN)]
    for d, c in enumerate(chips):
        P = codes(c, runs)
        Z = {k: np.load((run_dir if c >= E161.chips else runs["E16.1"]) / "partial" / f"{k}_{c}.npz") for k in IMAGES}
        Xs = [P[f"store_{i}_{bi}"] / 255.0 for i in i17]
        rho[:, d] = (r17[:, c] if c < 8 else r172[:, c - 8])[i17]
        for mi, law in enumerate(laws):
            own[mi, :, d] = band.law_factors(law, Xs)[1, 1]
        for ci, (run, j, name, cond, image) in enumerate(cases):
            first, cond = run == "E16.1", dict(cond)
            ec = dataclasses.replace(e15, adc_bits_ck=cond.get("ck_bits", e15.adc_bits_ck))
            seq = np.random.SeedSequence([(E161 if first else E162).seed_base, 1, bi, c, 0 if image else j])
            A = (e161 if first else e162).Chain(Wb, Xd, cond, ec, e14, E9Config(), E16Config(), np.random.SeedSequence([seed, 1, 1, bi, c]), seq)
            fp = e142m.sites(bi, c, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=seed), dataclasses.replace(E142Config(), seed_base=seed))
            g = group[d] = fp["g"]
            for ti, t in enumerate(T):
                A.base = A.rng = np.random.default_rng(np.random.SeedSequence([seed, 2, 1, bi, c, i17[ti]]))
                X, Xl, Xt = (Z[image][f"{t:g}_{bi}"] if image else P[f"use_{i17[ti]}_{bi}"]) / 255.0, Xs[ti][:e15.n_learn], Xs[ti][e15.n_learn:]
                k = A.renew(max(t / 2.0, 1.0), Xl, Xt)
                if ti == 0:
                    ms0[ci, d] = k["all"][OI]
                    s0 = band.shrunk(ms0[ci, d])
                S, k = A.use(t, Xl, Xt, k)
                ms[ci, ti, d] = k["all"][OI]
                cs, s, cd, ck, z = A.healthy(X, S, False)
                fc, fs = A.faulty(X, S, False, z, cd, ck, fp)
                u, v = A.statistics(X, cs, s, k, slice(None))[OI], A.statistics(X, fc, fs, k, slice(g, g + 1))[OI]
                sums = []
                for o in range(2):
                    H[ci, ti, d, :, :, o] = e17.three(u[o] / s0[o], w)[..., :2]
                    sums.append(e15m.window_mr(v[o] / s0[o, g], w))
                for si, (width, limits) in enumerate(SETTINGS):
                    model = OWN.get((run, name)) if limits.endswith("_own") else "limits"
                    if model is None:
                        continue
                    o = int(width == "constant")
                    q = inverse(width, ms[ci, ti, [d], o], ms0[ci, [d], o], own[MODELS_OWN.index(model), ti, [d]] if width == "law_own" else rho[ti, [d]], caps[stage])[0, g]
                    L = lim[model, limits.removesuffix("_own"), stage][o]
                    F[ci, ti, d, si] = ((sums[o][0] * q > L[0]) | (sums[o][1] * q * q > L[1])).mean(axis=0)
                A.cool()
    return {"healthy": H, "ms": ms, "first": ms0, "faulty": F, "law": rho, "law_own": own, "group": group}


def worker(arg):
    kind, i, run_dir = arg[0], arg[1], arg[-1]
    out = run_dir / ("partial" if kind in IMAGES else "records") / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = image_job(i, kind, *arg[2:-1]) if kind in IMAGES else tile_job(i, *arg[2:-1]) if kind == "tile" else limit_job(i, *arg[2:-1])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def set_limits(run_dir, run17, e, dev):
    """(model, share, stage) -> limits of the two window sums for both centres (replicates x centres x 2); entry 0 the sample."""
    sd = np.array([b[0].split(".")[0] for b in dev])
    W, out = e17.resamples(sd, e.n_boot, [e.seed_base, 11, 0]), {}
    for model in ("limits",) + MODELS_OWN:
        cal = [np.load(run17 / "records" / f"cal_{i}.npz")["cal"][ARM, UI][..., :2] if model == "limits" else np.load(run_dir / "records" / f"{model}_{i}.npz")["cal"] for i in range(len(dev))]
        for s in STAGES:
            ids = np.nonzero(sd == s)[0]
            own = np.concatenate([np.full(cal[i][0, ..., 0].size, i) for i in ids])
            for name, alpha in SHARES.items():
                q = np.empty((e.n_boot + 1, 2, 2))
                for o, k in np.ndindex(2, 2):
                    q[:, o, k] = e17.weighted_quantile(np.concatenate([cal[i][o, ..., k].ravel() for i in ids]), own, W, 1.0 - alpha)
                out[model, name, s] = q
    return out


def reported(a, b, L):
    """Share of the windows with a above the first or b above the second limit, for every row of L; for the first row also per chip."""
    first = ((a > L[0, 0]) | (b > L[0, 1])).reshape(len(a), -1).mean(axis=1)
    a, b = a.ravel(), b.ravel()
    on = (a > L[:, 0].min()) | (b > L[:, 1].min())
    x, y = a[on][:, None], b[on][:, None]
    u, inv = np.unique(L, axis=0, return_inverse=True)
    return (((x > u[None, :, 0]) | (y > u[None, :, 1])).sum(axis=0) / a.size)[inv.ravel()], first


def tables(run_dir, e, cases, use, ids, J, lims, caps):
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in ids]
    su, layer = np.array([use[b][0].split(".")[0] for b in ids]), [use[b][0] for b in ids]
    stages, tw = [s for s in STAGES if s in set(su)], np.array([J["tiles"][n] / layer.count(n) for n in layer])
    W, ck = e17.resamples(su, e.n_boot, [e.seed_base, 11, 1]), np.array([J["checks"][s] for s in stages], float)
    put = lambda name, v: dict(zip((name, "lo", "hi"), e17.interval(v, e.level)))  # noqa: E731
    rates, kept, arrays, seen, V = [], [], [], [], {}
    for ci, (run, _, name, _, _) in enumerate(cases):
        for si, (width, limits) in enumerate(SETTINGS):
            model = OWN.get((run, name)) if limits.endswith("_own") else "limits"
            if model is None:
                continue
            o, key, over = int(width == "constant"), {"run": run, "condition": name, "width": width, "limits": limits}, []
            for ti, t in enumerate(e.t):
                h, one = np.empty((e.n_boot + 1, len(ids))), np.empty((len(e.chips), len(ids)))           # share of a tile per replicate; share of an array
                for b, (r, s) in enumerate(zip(R, su)):
                    rho = r["law_own"][MODELS_OWN.index(model), ti] if width == "law_own" else r["law"][ti]
                    q = inverse(width, r["ms"][ci, ti, :, o], r["first"][ci, :, o], rho, caps[s])[:, None]
                    x = r["healthy"][ci, ti, :, :, :, o].astype(np.float64)
                    h[:, b], one[:, b] = reported(x[..., 0] * q, x[..., 1] * q * q, lims[model, limits.removesuffix("_own"), s][:, o])
                st = np.stack([(W * h)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1)
                ch = np.stack([one[:, su == s].mean(axis=1) for s in stages], axis=1)
                parts = [(s, st[:, i], ch[:, i], h[0, su == s].max()) for i, s in enumerate(stages)] + [("network", st @ (ck / ck.sum()), ch @ (ck / ck.sum()), h[0].max())]
                rates += [{**key, "t_rel": t, "part": part, **put("windows_reported", v), "lowest_chip": float(c_.min()), "highest_chip": float(c_.max()), "largest_tile": float(m_)} for part, v, c_, m_ in parts]
                over.append([v for _, v, _, _ in parts])
                g = np.sort(one.ravel())[::-1]
                arrays.append({**key, "t_rel": t, "arrays": g.size, "without_a_report": float((g == 0).mean()), "above_one_percent": float((g > e.level_kept).mean()), "largest": float(g[0]),
                               "reports_from_top_tenth": float(g[:round(g.size / 10)].sum() / g.sum()) if g.any() else 0.0})
                D = np.stack([r["faulty"][ci, ti, :, si].mean(axis=0) for r in R])
                for f, v in [(f_, D[:, i]) for i, f_ in enumerate(FAULTS)] + [("nine", D[:, NINE].mean(axis=1))]:
                    seen.append({**key, "t_rel": t, "fault": f, **put("tiles", (W @ (tw * v)) / (W @ tw))})
            for pi, part in enumerate(stages + ["network"]):
                x = np.stack([v[pi] for v in over])                                                      # ages x replicates
                at = {t: "kept" if b_ <= e.level_kept else "exceeded" if a_ > e.level_kept else "open" for t, (_, a_, b_) in zip(e.t, [e17.interval(v, e.level) for v in x])}
                every = "exceeded" if "exceeded" in at.values() else "open" if "open" in at.values() else "kept"
                V[run, name, width, limits, part] = x.max(axis=0)
                kept.append({**key, "part": part, **put("largest_rate", V[run, name, width, limits, part]), "at_t_rel": e.t[int(x[:, 0].argmax())], "every_age": every, **{f"at_{t:g}_t0": v for t, v in at.items()}})
    return rates, kept, arrays, seen, V


def main() -> int:
    global _D, _LAWS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E16.5")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, r8 = E165Config(), ROOT / E17_8_RUN
    names = json.loads((r8 / "config.json").read_text(encoding="utf-8"))["plan"]["runs"]
    runs = {k: ROOT / "results" / k / names[k] for k in ("E17", "E17.2", "E16.1", "E16.2")}
    e17c, e15, e14 = plan17(runs["E17"])
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use, dev = [tuple(b) for b in J["blocks"]["use"]], [tuple(b) for b in J["blocks"]["dev"]]
    first = {}
    for i, b in enumerate(use):
        first.setdefault(b[0].split(".")[0], []).append(i)
    ids, old = sorted(i for v in first.values() for i in v[:2]), sorted(v[0] for v in first.values())      # old: tiles that are compared with E16.1 and E16.2
    if args.smoke:
        e, old = dataclasses.replace(e, seed_base=20261359, t=(1.0, 1e4), chips=(4, 8), n_boot=200), old[:1]
    else:
        ids = list(range(len(use)))
    h0 = net14.file_hashes(base_inputs(("E16.5/E16_5_more_arrays.py", "E16.5/E16_5_config.py", "E16.5/E16_5_protocol.md", "E16.5/independent/e165_check.py", "E16.1/E16_1_departures.py", "E16.1/E16_1_config.py",
                                        "E16.2/E16_2_conversion.py", "E16.2/E16_2_config.py", "E16.3/E16_3_computed_width.py", "E16.3/E16_3_config.py", "E16/E16_nonideal.py", "E16/E16_config.py",
                                        "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py",
                                        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py"))
                           + [runs["E17"] / "limits.csv", r8 / "config.json", r8 / "references.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E16.5: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e16_5": dataclasses.asdict(e), "runs": {**{k: v.name for k, v in runs.items()}, "E17.8": r8.name}, "cases": [(r, j, n) for r, j, n, _, _ in CASES], "settings": SETTINGS,
                                  "shares": SHARES, "own": [[*k, v] for k, v in OWN.items()], "claims": CLAIMS, "faults": FAULTS, "tiles": ids, "compared": old, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CASES)} conditions, {len(SETTINGS)} settings of width and limits, {len(e.t)} ages, {len(ids) * len(e.chips)} arrays")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    _D, _LAWS = e17.Design(e17c, e14, e15), {}
    for model in MODELS_OWN:
        i = next(i for i, v in enumerate(E11_VARIANTS) if v[1] == model and v[2] == E11_VARIANTS[0][2])
        lw = build_laws(i, E11_VARIANTS[i], E9Config(), E11Config(), list(e17c.t))
        _LAWS[model] = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    with open(r8 / "references.csv", newline="", encoding="utf-8") as fh:
        caps = {r["stage"]: float(r["cap"]) for r in csv.DictReader(fh)}
    log.info("network and laws ready (%.0f s)", time.perf_counter() - t0)
    pooled([(m, i, b, m, e17c, e15, e14, runs["E17"], run_dir) for m in MODELS_OWN for i, b in enumerate(dev)], e, log, t0, worker)
    lims = set_limits(run_dir, runs["E17"], e, dev)
    lim = {k: v[0] for k, v in lims.items()}
    net14.write_csv(run_dir / "limits.csv", [{"devices": e14.model if m == "limits" else m, "share_above_each": SHARES[s], "stage": st, "centre": ("probe", "zero")[o], "sum": ("running_sum", "sum_of_squares")[k],
                                              **dict(zip(("limit", "lo", "hi"), e17.interval(v[:, o, k], e.level)))} for (m, s, st), v in lims.items() for o in range(2) for k in range(2)])
    pooled([(k, c, use, e, e17c, e15, run_dir) for c in e.chips for k in IMAGES], e, log, t0, worker)
    common = (e17c, e15, e14, runs, run_dir, lim, caps)
    pooled([("tile", i, use, e, e.chips, CASES, *common, run_dir) for i in ids], e, log, t0, worker)
    # against the earlier runs
    with open(runs["E17"] / "limits.csv", newline="", encoding="utf-8") as fh:
        ref = {(r["rule"], r["stage"]): (float(r["running_sum"]), float(r["sum_of_squares"])) for r in csv.DictReader(fh) if (r["arm"], r["limits"]) == (MAIN_ARM, "stage")}
    log.info("R0: limits against those of E17, largest difference %.1e", max(float(np.abs(lim["limits", "full", s][o] / np.array(ref[f"{OFFS[o]}_shrunk", s]) - 1.0).max()) for s in STAGES for o in range(2)))
    a, b = limit_job(0, dev[0], e14.model, e17c, e15, e14, runs["E17"])["cal"], np.load(runs["E17"] / "records" / "cal_0.npz")["cal"][ARM, UI][..., :2]
    log.info("R0: development arrays of tile 0 with the device model of the limits against E17, largest difference %.1e", float(np.abs(a / np.maximum(b, 1e-6) - 1.0).max()))
    e3, bad, n, off = dataclasses.replace(e, t=E161.t, chips=(0,)), 0, 0, 0.0
    for i in old:
        z = tile_job(i, use, e3, (0,), CASES, *common)
        L, q = lim["limits", "full", use[i][0].split(".")[0]][0], np.array([[inverse("measured", z["ms"][ci, ti, :, 0], z["first"][ci, :, 0], None, None) for ti in range(3)] for ci in range(len(CASES))])
        x = z["healthy"][..., 0, :].astype(np.float64)
        x = np.maximum(x[..., 0] * q[:, :, :, None] / L[0], np.sqrt(x[..., 1]) * q[:, :, :, None] / np.sqrt(L[1]))
        for ci, (run, j, *_) in enumerate(CASES):
            y = np.load(runs[run] / "records" / f"tile_{i}.npz")["healthy"][j, c161.RULES.index(e163.RULE), :, :1]
            d = np.abs(x[ci] - y) / np.maximum(y, 1e-2)
            bad, n, off = bad + int((d > 2e-3).sum()), n + d.size, max(off, float(d.max()))
    log.info("R0: windows of %d tiles on chip 0 with the measured width against E16.1 and E16.2: %d of %d differ by more than the rounding to 16 bits, largest difference %.1e", len(old), bad, n, off)
    pooled([(k, 0, use, dataclasses.replace(e, t=(1e4,) if args.smoke else E161.t), e17c, e15, run_dir) for k in IMAGES], e, log, t0, worker)
    for k in IMAGES:
        x, y = np.load(run_dir / "partial" / f"{k}_0.npz"), np.load(runs["E16.1"] / "partial" / f"{k}_0.npz")
        d = [np.abs(x[n_].astype(int) - y[n_].astype(int)) for n_ in x.files]
        log.info("R0: input codes of the change %s on chip 0 against E16.1: %d of %d differ, largest difference %d", k, sum(int((v > 0).sum()) for v in d), sum(v.size for v in d), max(int(v.max()) for v in d))
    again, z = tile_job(ids[0], use, e, e.chips, CASES, *common), np.load(run_dir / "records" / f"tile_{ids[0]}.npz")
    log.info("R2: first tile computed again, every record equal: %s", all(np.array_equal(v, z[k_], equal_nan=k_ == "faulty") for k_, v in again.items()))
    rates, kept, arrays, seen, V = tables(run_dir, e, CASES, use, ids, J, lims, caps)
    claims, prim = [(f"largest over the ages of the windows of healthy groups reported over the network, minus {e.level_kept:g}: {n} of {r}, width {w}, limits {s}", V[r, n, w, s, "network"] - e.level_kept) for r, n, w, s in CLAIMS], []
    p = [e17.p_value(v) for _, v in claims]
    for i, ((what, v), x, h) in enumerate(zip(claims, p, net14.holm(p))):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": f"P{i + 1}", "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": x, "p_holm": h})
    for name, x in (("rates", rates), ("kept", kept), ("arrays", arrays), ("detection", seen), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", x)
    for r in kept:
        if r["width"] in ("law", "median", "law_own") and r["part"] == "network":
            log.info("%s %s, width %s, limits %s: largest rate %.4f (%.4f to %.4f) at %g t0, 1 %% %s", *(r[k] for k in ("run", "condition", "width", "limits", "largest_rate", "lo", "hi", "at_t_rel", "every_age")))
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
