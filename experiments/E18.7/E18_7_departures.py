#!/usr/bin/env python3
"""E18.7: the conditions of E16.1 and E16.2 in the transformer of E18: other devices, a variance that columns share, converters, temperature, noise, lines and
images, each with the limits of E18, and the changed devices with their own law and limits.

Run from the project root:

    python experiments/E18.7/E18_7_departures.py              (full run)
    python experiments/E18.7/E18_7_departures.py --smoke      (pipeline check: every tenth tile, one chip, two ages)
    python experiments/E18.7/E18_7_departures.py --resume results/E18.7/<runstamp>

Needs the run of E18 (partial/, records/), the weights in data/E18 and a C compiler. Outputs per run: results/E18.7/<runstamp>/{config.json, limits.csv, rates.csv,
kept.csv, detection.csv, nine.csv, accuracy.csv, primary.csv, records/*.npz}, logs/E18.7/E18.7_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the stored input codes

import argparse  # noqa: E402
import copy  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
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
from E15_config import FAULTS  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E16_config import E16Config  # noqa: E402
from E16_1_config import CONDITIONS as C161  # noqa: E402
from E16_2_config import CONDITIONS as C162  # noqa: E402
import E16_2_conversion as e162  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
import E17_8_shared_converter as e178  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_4_renewal_interval as e184  # noqa: E402
from E18_7_config import CLAIMS, CONDITIONS, E17_RUN, E18_RUN, IMAGES, OWN, OWN_WIDTHS, SHARES, WIDTHS, E187Config  # noqa: E402

EXP, C18 = "E18.7", E18Config()
DEFINED = {"E16.1": dict(C161), "E16.2": dict(C162)}
CASES = CONDITIONS + tuple(("images", n) for n in IMAGES)
CENTRES = ("probe", "zero")
OI = [e18.CENTRES.index(o) for o in CENTRES]
MODELS_OWN = tuple(dict.fromkeys(OWN.values()))
_D = _LAWS = None


# ---------------------------------------------------------------------------
# arrays
# ---------------------------------------------------------------------------

class Tile(e18.Array):
    """The array of E18 in the place of the one that E16's departures start from."""

    def __init__(self, Wb, X_learn, dev, e15, e14, e9, seq):
        super().__init__(self.chip, self.block, e15, e14, e9, seq)

    def renew(self, t, _, Xt, white):
        k = super().renew(t, None, Xt, white)
        self.last = k["all"]
        return k


class Chain(e162.Chain, Tile):
    """A tile of a chip of E18 with the departures of a condition of E16.1 or E16.2."""

    def __init__(self, chip, block, cond, e15, e14, seq, extra):
        self.chip, self.block = chip, block
        super().__init__(chip.D.V[block[0]][block[1]:block[1] + 128, block[2]:block[2] + block[3]], None, cond, e15, e14, E9Config(), E16Config(), seq, extra)


class Draws:
    """The three draws of read noise of E18 at an age: of the probe, of the test inferences, and in use. In the first and in the third the data columns take the noise
    of the chip."""

    def __init__(self, rng, chip, A, i):
        self.rng, self.given = rng, [chip.noise(A.name, 1 + 2 * i)[(slice(None),) + A.at], None, chip.noise(A.name, 2 + 2 * i)[(slice(None),) + A.at]]

    def standard_normal(self, shape):
        n, g = self.rng.standard_normal(shape), self.given.pop(0)
        if g is not None:
            n[:, :, :g.shape[2]] = g
        return n


def array(D, model, cond, si, b, c, block, e15, e14, extra, chip=None):
    """Array c of a tile (si 0: development) under a condition, its chip with the devices of the model, and its fault site."""
    chip = chip or e18.Chip(D, MODELS[model], (C18.seed_base, 9, si, c), block[0])
    A = Chain(chip, block, {**cond, "model": model}, e15, dataclasses.replace(e14, model=model), np.random.SeedSequence([C18.seed_base, 8, si, b, c, 0]), extra)
    return A, chip, e142m.sites(b, c, A.R, A.K, A.m, *[dataclasses.replace(k(), seed_base=C18.seed_base) for k in (E151Config, E142Config)])


def windows(A, X, S, k, z_fp, s0, w):
    """Window sums over the width of t0 for both centres: every healthy group, and with every fault the group that holds it."""
    c, s, cd, ck, z = A.healthy(X, S, False)
    fc, fs = A.faulty(X, S, False, z, cd, ck, z_fp)
    g = z_fp["g"]
    u, v = A.statistics(X, c, s, k, slice(None))[OI], A.statistics(X, fc, fs, k, slice(g, g + 1))[OI]
    return [np.stack([e17.three(x[o] / q, w)[..., :2] for o, q in ((0, a), (1, b))], axis=-2) for x, a, b in ((u, s0[0], s0[1]), (v, s0[0, g], s0[1, g]))]


def tile_job(b, use, e, e15, e14, chips):
    """A tile under every condition of the arrays: window sums over the width of t0, mean squares of the test inferences at the renewal of t0 (before a change of the
    temperature) and at the last renewal, factors of the laws of the other devices."""
    D, block, w = _D, use[b], e15.window
    K, nw, n = block[3] // e14.m, math.prod(e15.eval_runs) // w, (len(CONDITIONS), len(e.t), chips)
    H, F = np.zeros(n + (nw, K, 2, 2), np.float16), np.zeros(n + (nw, len(FAULTS), 2, 2), np.float16)
    ms, ms0, group, own = np.zeros(n + (2, K)), np.zeros((len(CONDITIONS), chips, 2, K)), np.zeros(chips, np.int32), np.ones((len(MODELS_OWN), len(e.t), chips))
    at = [C18.t.index(t) for t in e.t]
    W, q, p = D.V[block[0]][block[1]:block[1] + 128, block[2]:block[2] + block[3]], float(D.q[block[0]][block[1] // 128, block[2]]), D.probe[block[0]][block[1]:block[1] + 128]
    laws = [e18.Law(W, p, q, {k: v if k == "v" else v[at] for k, v in _LAWS[m].items()}, e.t, e.law_draws, dataclasses.replace(e14, model=m), e15, E9Config(), (e.seed_base, 5, b, mi)) for mi, m in enumerate(MODELS_OWN)]
    for c in range(chips):
        P, chip = np.load(ROOT / E18_RUN / "partial" / f"use_{c}.npz"), {}
        Xs, X = [[P[f"{r}_{i}_{b}"] / 127.0 for i in at] for r in ("store", "use")]
        for mi, law in enumerate(laws):
            own[mi, :, c] = law.factors(Xs)[OI[0]]
        for ci, (run, name) in enumerate(CONDITIONS):
            cond = DEFINED[run][name]
            model = cond.get("model", C18.model)
            A, chip[model], fp = array(D, model, cond, 1, b, c, block, e15, e14, np.random.SeedSequence([e.seed_base, 1, b, c, ci]), chip.get(model))
            group[c] = fp["g"]
            for ti, t in enumerate(e.t):
                A.base = A.rng = Draws(np.random.default_rng(np.random.SeedSequence([C18.seed_base, 8, 1, b, c, 1 + at[ti]])), chip[model], A, at[ti])
                Xt = Xs[ti][e15.n_learn:]
                k = A.renew(max(t / 2.0, 1.0), None, Xt)
                if ti == 0:
                    ms0[ci, c] = k["all"][OI]
                    s0 = band.shrunk(ms0[ci, c])
                S, k = A.use(t, None, Xt, k)
                ms[ci, ti, c] = k["all"][OI]
                H[ci, ti, c], F[ci, ti, c] = windows(A, X[ti], S, k, fp, s0, w)
                A.cool()
    return {"healthy": H, "faulty": F, "ms": ms, "first": ms0, "group": group, "law_own": own}


def changed(pixels, kind, idx, seed):
    """Pixel values 0 to 255 of the images idx after the change, before they are enlarged (E16.1)."""
    x = pixels[idx].astype(np.float32)
    if kind == "noisy":
        return np.clip(x + 25.0 * np.stack([np.random.default_rng(np.random.SeedSequence([seed, 8, int(i)])).standard_normal(x.shape[1:]) for i in idx]).astype(np.float32), 0.0, 255.0)
    return np.clip(x * np.float32(0.7 if kind == "dim" else 1.3), 0.0, 255.0)


def image_job(kind, c, use, picked, e, e15, e14):
    """The changed images in use on chip c, with the factors of the renewal from the unchanged ones: window sums on the arrays of base, and the classes."""
    D, w = copy.copy(_D), e15.window
    idx = _D.images["use"]
    D.pixels = changed(_D.pixels, kind, idx, e.seed_base)
    pos = [e18.positions(_D, use, (7, 1, c), e15.eval_runs, len(idx))[b] for b in picked]
    whole, P, H, F, pred = e18.Chip(_D, MODELS[C18.model], (C18.seed_base, 9, 1, c)), np.load(ROOT / E18_RUN / "partial" / f"use_{c}.npz"), [], [], []
    for t in e.t:
        i = C18.t.index(t)
        whole.at(max(t / 2.0, 1.0), 1 + 2 * i)
        gain = whole.gains("probe")
        whole.at(t, 2 + 2 * i)
        X, y = e18.run_images(D, np.arange(len(idx)), [use[b] for b in picked], pos, whole, gain)
        pred.append(y)
        out = []
        for j, b in enumerate(picked):
            A, _, fp = array(_D, C18.model, DEFINED["E16.1"]["base"], 1, b, c, use[b], e15, e14, np.random.SeedSequence([e.seed_base, 1, b, c, 0]), whole)
            A.base = A.rng = Draws(np.random.default_rng(np.random.SeedSequence([C18.seed_base, 8, 1, b, c, 1 + i])), whole, A, i)
            Xt = P[f"store_{i}_{b}"][e15.n_learn:] / 127.0
            S, k = A.use(t, None, Xt, A.renew(max(t / 2.0, 1.0), None, Xt))
            s0 = band.shrunk(np.load(ROOT / E18_RUN / "records" / f"use_{b}.npz")["ms"][OI, 0, c])
            out.append(windows(A, X[j] / 127.0, S, k, fp, s0, w))
        H.append([o[0] for o in out])
        F.append([o[1] for o in out])
    return {"healthy": np.array(H, np.float16), "faulty": np.array(F, np.float16), "pred": np.stack(pred)}


def limit_job(i, dev, model, chips, e15, e14):
    """Development arrays of E18 with other devices at t0: window sums of the healthy groups for both centres (centre, chip, window, group, sum)."""
    out = []
    for c in range(chips):
        A, chip, _ = array(_D, model, DEFINED["E16.1"]["base"], 0, i, c, dev[i], e15, e14, np.random.SeedSequence([0]))
        P = np.load(ROOT / E18_RUN / "partial" / f"dev_{c}.npz")
        A.base = A.rng = Draws(np.random.default_rng(np.random.SeedSequence([C18.seed_base, 8, 0, i, c, 1])), chip, A, 0)
        X, Xt = P[f"use_0_{i}"] / 127.0, P[f"store_0_{i}"][e15.n_learn:] / 127.0
        k = A.renew(1.0, None, Xt)
        S, k = A.use(1.0, None, Xt, k)
        cs, s, *_ = A.healthy(X, S, False)
        u, s0 = A.statistics(X, cs, s, k, slice(None))[OI], band.shrunk(k["all"][OI])
        out.append([e17.three(u[o] / s0[o], e15.window)[..., :2] for o in range(2)])
    return {"healthy": np.moveaxis(np.array(out, np.float32), 0, 1)}


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables_of(run_dir, dev, use, picked, e, e14):
    """Tiles, their weights and replicates as in E18.4; the limits (model, share) -> replicates x tiles x centres x 2, once they are set."""
    T = e184.Tables(_D, dev, use, e, e14)
    T.su, T.tile_w = T.su[picked], T.tile_w[picked]
    T.Wu = e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    keep = [i for i, x in enumerate(T.stages) if x in set(T.su)]
    T.stages, T.stage_w = [T.stages[i] for i in keep], T.stage_w[keep] / T.stage_w[keep].sum()
    L, kept = {}, run_dir / "records" / "limits.npz"
    if kept.exists():
        z = np.load(kept)
        return T, {tuple(k.split("|")): z[k] for k in z.files}
    for model in ("limits",) + MODELS_OWN:
        N = [n[OI, 0] if model == "limits" else np.load(run_dir / "records" / f"{model}_{i}.npz")["healthy"] for i, n in enumerate(T.N)]
        for name, share in SHARES.items():
            L[model, name] = np.zeros((e.n_boot + 1, len(picked), 2, 2))
            for p in T.stages:
                ids = np.nonzero(T.sd == p)[0]
                own = np.concatenate([np.full(N[i][0, ..., 0].size, i) for i in ids])
                for o, j in np.ndindex(2, 2):
                    L[model, name][:, T.su == p, o, j] = e17.weighted_quantile(np.concatenate([N[i][o, ..., j].ravel() for i in ids]), own, T.Wd, 1.0 - share)[:, None]
    np.savez_compressed(kept, **{"|".join(k): v for k, v in L.items()})
    return T, L


def case_job(ci, picked, dev, use, e, e14, run_dir):
    """All rows of one condition, and the replicates of the rates and of the nine faults."""
    T, L = tables_of(run_dir, dev, use, picked, e, e14)
    run, name = CASES[ci]
    image, R = run == "images", []
    for b in picked:                                                                                 # the changed images ran on the arrays of base
        z, j = np.load(run_dir / "records" / f"tile_{b}.npz"), 0 if image else ci
        R.append({"group": z["group"], "law_own": z["law_own"], **{k: z[k][j] for k in (("ms", "first") if image else ("ms", "first", "healthy", "faulty"))}})
    Z = [np.load(run_dir / "records" / f"{name}_{c}.npz") for c in range(e.chips)] if image else None
    Z = {k: np.stack([z[k] for z in Z], axis=2) for k in ("healthy", "faulty")} if image else None                                    # ages x tiles x chips x ..
    rho = [np.load(ROOT / E18_RUN / "records" / f"use_{b}.npz")["rho"][OI[0]][[C18.t.index(t) for t in e.t], :e.chips] for b in picked]
    rows, V, nine = {k: [] for k in ("rates", "kept", "detection", "nine")}, {}, [FAULTS.index(f) for f in e17.HARM]
    put = lambda what, v: dict(zip((what, "lo", "hi"), e17.interval(v, e.level)))  # noqa: E731
    settings = [(w, "limits", s) for w in WIDTHS for s in SHARES] + ([(w, OWN[run, name], s) for w in OWN_WIDTHS for s in SHARES] if (run, name) in OWN else [])
    parts = T.stages + ["network"]
    for width, model, share in settings:
        o, own = int(width == "constant"), "" if model == "limits" else "_own"
        lim, key, over = L[model, share][:, :, o], {"run": run, "condition": name, "width": width}, []
        for ti, t in enumerate(e.t):
            H, F = [], []
            for b, r in enumerate(R):
                h, f = (Z["healthy"][ti, b], Z["faulty"][ti, b]) if image else (r["healthy"][ti], r["faulty"][ti])                 # chips x windows x groups x centres x 2
                v = np.ones((e.chips, 8)) if width == "constant" else e177.inverse("law" if width == "law_own" else width, r["ms"][ti, :, o], r["first"][:, o], r["law_own"][MODELS_OWN.index(model), ti] if width == "law_own" else rho[b][ti])
                H.append(h[..., o, :].astype(np.float64) * np.stack([v, v * v], axis=-1)[:, None])
                v = v[np.arange(e.chips), r["group"]]
                F.append(f[..., o, :].astype(np.float64) * np.stack([v, v * v], axis=-1)[:, None, None])
            st = T.by_stage(np.stack([e18.over(lim[:, b], h[..., 0], h[..., 1]) for b, h in enumerate(H)], axis=1))
            over.append(np.column_stack([st, st @ T.stage_w]))
            rows["rates"] += [{**key, "limits": share + own, "t_rel": t, "part": p, **put("windows_reported", over[-1][:, i])} for i, p in enumerate(parts)]
            seen = {share + own: np.stack([np.stack([e18.over(lim[:1, b], f[:, :, fi, 0], f[:, :, fi, 1])[0] for b, f in enumerate(F)]) for fi in range(len(FAULTS))])[:, None] * np.ones((1, len(T.Wu), 1))}
            if share == "full":                                                                       # both limits of every kind times one factor: alpha_window of the healthy windows reported
                fac = np.empty((len(T.Wu), len(picked)))
                for p in T.stages:
                    ids = np.nonzero(T.su == p)[0]
                    v = [e178.level(H[b], lim[0, b]).ravel() for b in ids]
                    fac[:, ids] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), T.Wu, 1.0 - e.alpha_window)[:, None]
                seen["matched" + own] = np.stack([np.stack([e178.above(e178.level(f[:, :, fi], lim[0, b]), fac[:, b]) for b, f in enumerate(F)], axis=1) for fi in range(len(FAULTS))])
            for limits, x in seen.items():
                D_ = [T.average(v, "tiles") for v in x]
                rows["detection"] += [{**key, "limits": limits, "t_rel": t, "fault": f, **put("tiles", v)} for f, v in zip(FAULTS, D_)]
                V["nine", width, limits, ti] = np.mean([D_[i] for i in nine], axis=0)
                rows["nine"].append({**key, "limits": limits, "t_rel": t, **put("nine_tiles", V["nine", width, limits, ti])})
        x = np.stack(over)                                                                           # ages x replicates x parts
        for i, p in enumerate(parts):
            at = ["kept" if hi <= e.level_kept else "exceeded" if lo > e.level_kept else "open" for _, lo, hi in (e17.interval(v, e.level) for v in x[..., i])]
            rows["kept"].append({**key, "limits": share + own, "part": p, **put("largest_rate", x[..., i].max(axis=0)), "at_t_rel": e.t[int(x[:, 0, i].argmax())],
                                 "every_age": "exceeded" if "exceeded" in at else "open" if "open" in at else "kept", **{f"at_{t:g}_t0": v for t, v in zip(e.t, at)}})
        V["largest", width, share + own] = x[..., -1].max(axis=0)
    return {"rows": np.array(json.dumps(rows)), **{"|".join(map(str, k)): v for k, v in V.items()}}


def worker(arg):
    kind, name, run_dir = arg[0], arg[1], arg[-1]
    out = run_dir / "records" / f"{name}.npz"
    if out.exists():
        return name, 0.0
    t0 = time.perf_counter()
    rec = {"limit": limit_job, "tile": tile_job, "image": image_job, "case": case_job}[kind](*arg[2:-1])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return name, time.perf_counter() - t0


def main() -> int:
    global _D, _LAWS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E18.7")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, (_, e15, e14) = E187Config(), plan17(ROOT / E17_RUN)
    if args.smoke:
        e = dataclasses.replace(e, chips=1, dev_chips=2, t=(1.0, 1e4), law_draws=8, n_boot=100, workers=1)
    own = ("E18.7/E18_7_departures.py", "E18.7/E18_7_config.py", "E18.7/E18_7_protocol.md", "E18.7/independent/e187_check.py", "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py",
           "E16/E16_nonideal.py", "E16/E16_config.py", "E16.1/E16_1_departures.py", "E16.1/E16_1_config.py", "E16.2/E16_2_conversion.py", "E16.2/E16_2_config.py", "E17.2/E17_2_band_width.py", "E17.7/E17_7_tile_median.py",
           "E17.8/E17_8_shared_converter.py", "E17.10/E17_10_renewal_interval.py", "E14.4/E14_4_costly_faults.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    r18 = ROOT / E18_RUN
    h0 = net14.file_hashes(base_inputs(own) + [ROOT / r / "config.json" for r in (E17_RUN, E18_RUN)] + [p for d in ("partial", "records") for p in sorted((r18 / d).glob("*.npz"))] + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values() and not args.smoke:
        print("E18.7: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e18_7": dataclasses.asdict(e), "e18": dataclasses.asdict(C18), "e16": dataclasses.asdict(E16Config()), "runs": [E17_RUN, E18_RUN], "conditions": [[r, n, DEFINED[r][n]] for r, n in CONDITIONS], "images": IMAGES, "widths": WIDTHS,
                                  "own": [[*k, v] for k, v in OWN.items()], "shares": SHARES, "claims": CLAIMS, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CASES)} conditions, {len(e.t)} ages, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    e18._LIB = e18.compiled()
    D = _D = e18._D = e18.Design(C18, e14, e15)
    dev, use = D.tiles()
    picked, _LAWS = list(range(0, len(use), 10 if args.smoke else 1)), {}
    for model in MODELS_OWN:
        i = next(i for i, v in enumerate(E11_VARIANTS) if v[1] == model and v[2] == E11_VARIANTS[0][2])
        lw = build_laws(i, E11_VARIANTS[i], E9Config(), E11Config(), list(C18.t))
        _LAWS[model] = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("network and laws ready: %d tiles (%.0f s)", len(picked), time.perf_counter() - t0)
    pooled([("limit", f"{m}_{i}", i, dev, m, e.dev_chips, e15, e14, run_dir) for m in MODELS_OWN for i in range(len(dev))], e, log, t0, worker)
    a = limit_job(0, dev, C18.model, C18.dev_chips, e15, e14)["healthy"]
    log.info("R0: development arrays of the first tile with the devices of the limits against E18, largest difference %.1e", float(np.abs(a - np.load(r18 / "records" / "dev_0.npz")["healthy"][OI, 0]).max()))
    pooled([("tile", f"tile_{b}", b, use, e, e15, e14, e.chips, run_dir) for b in picked] + [("image", f"{k}_{c}", k, c, use, picked, e, e15, e14, run_dir) for k in IMAGES for c in range(e.chips)], e, log, t0, worker)
    off, n = [0.0, 0.0, 0.0], [C18.t.index(t) for t in e.t]
    for b in picked:                                                                                 # base against E18; the records hold 16 bits
        z, old = np.load(run_dir / "records" / f"tile_{b}.npz"), np.load(r18 / "records" / f"use_{b}.npz")
        for q, k in enumerate(("healthy", "faulty")):
            y = np.moveaxis(old[k][OI][:, n, :e.chips], 0, -2)                                       # ages x chips x windows x groups (faults) x centres x 2
            off[q] = max(off[q], float((np.abs(z[k][0] - y) / np.maximum(y, 1e-2)).max()))
        off[2] = max(off[2], float(np.abs(z["ms"][0] / np.moveaxis(old["ms"][OI][:, n, :e.chips], 0, 2) - 1.0).max()))
    log.info("R0: condition base against E18, largest relative difference: windows %.1e, with a fault %.1e (rounding to 16 bits 4.9e-04), mean squares %.1e", *off)
    first = run_dir / "records" / f"tile_{picked[0]}.npz"
    again, old = tile_job(picked[0], use, e, e15, e14, e.chips), np.load(first)
    log.info("R2: first tile computed again, every record equal: %s", all(np.array_equal(v, old[k]) for k, v in again.items()))
    T, L = tables_of(run_dir, dev, use, picked, e, e14)
    pooled([("case", f"case_{i}", i, picked, dev, use, e, e14, run_dir, run_dir) for i in range(len(CASES))], e, log, t0, worker)
    rows, Q = {k: [] for k in ("rates", "kept", "detection", "nine")}, {}
    for i, case in enumerate(CASES):
        z = np.load(run_dir / "records" / f"case_{i}.npz")
        for k, v in json.loads(str(z["rows"])).items():
            rows[k] += v
        Q[case] = z["largest|median|quarter"]
    rows["limits"] = [{"devices": C18.model if m == "limits" else m, "limits": s, "kind": p, "centre": CENTRES[o], "sum": ("running_sum", "sum_of_squares")[j], **dict(zip(("limit", "lo", "hi"), e17.interval(v[:, T.su == p][:, 0, o, j], e.level)))}
                      for (m, s), v in L.items() for p in T.stages for o, j in np.ndindex(2, 2)]
    y = D.y[D.images["use"]]
    rows["accuracy"] = [{"images": k, "t_rel": t, "accuracy": float(v.mean()), "lowest_chip": float(v.min()), "highest_chip": float(v.max())} for k in ("unchanged",) + IMAGES for ti, t in enumerate(e.t)
                        for v in [np.array([((np.load(r18 / "partial" / f"use_{c}.npz")[f"pred_{n[ti]}"] if k == "unchanged" else np.load(run_dir / "records" / f"{k}_{c}.npz")["pred"][ti]) == y).mean() for c in range(e.chips)])]]
    rows["primary"] = e1710.claims_table([(f"largest over the ages of the healthy windows reported over the network, minus {e.level_kept:g}: {c} of {r}, width median, limits quarter", Q[r, c] - e.level_kept) for r, c in CLAIMS], e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    for r in rows["kept"]:
        if r["part"] == "network" and r["limits"].startswith("quarter"):
            log.info("%s %s, %s, %s: largest rate %.4f (%.4f to %.4f) at %g t0, 1 %% %s", *(r[k] for k in ("run", "condition", "width", "limits", "largest_rate", "lo", "hi", "at_t_rel", "every_age")))
    for r in rows["nine"]:
        if r["t_rel"] == e.t_primary and r["limits"].startswith("matched"):
            log.info("nine faults, %s %s, %s, %s, t/t0 %g: %.4f (%.4f to %.4f)", *(r[k] for k in ("run", "condition", "width", "limits", "t_rel", "nine_tiles", "lo", "hi")))
    for r in rows["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
