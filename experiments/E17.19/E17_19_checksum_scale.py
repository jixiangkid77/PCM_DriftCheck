#!/usr/bin/env python3
"""E17.19: the band when the checksum column stores 1, 2, 3 or 4 times the mean of its 16 columns, in both networks.

Run from the project root:

    python experiments/E17.19/E17_19_checksum_scale.py              (full run)
    python experiments/E17.19/E17_19_checksum_scale.py --smoke      (pipeline check: every tenth tile, one chip, two ages, two development chips)
    python experiments/E17.19/E17_19_checksum_scale.py --resume results/E17.19/<runstamp>

Needs the runs named in the configuration. Every scale has limits of its own, which are set at t0 on development arrays of that scale. Outputs per run:
results/E17.19/<runstamp>/{config.json, range.csv, limits.csv, rates.csv, detection.csv, nine.csv, primary.csv, records/*.npz}, logs/E17.19/E17.19_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the stored input codes

import argparse  # noqa: E402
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
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS as FAULTS_15  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
import E17_15_test_inferences as e1715  # noqa: E402
import E17_18_shared_check as e1718  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E17_19_config import E172_RUN, E176_RUN, E17_RUN, E18_RUN, LOSES, MORE_FAULTS, SCALES, SHARES, WIDTHS, E1719Config  # noqa: E402

EXP, NETS, C18, E2 = "E17.19", e1715.NETS, e1715.C18, E172Config()
FAULTS = FAULTS_15 + MORE_FAULTS
AGES = C18.t                                             # ages of the earlier runs; the draws of the law run over all of them
e1710.FAULTS = FAULTS                                    # the tables of E17.10 for these faults
_S, _LAW, _X0 = {}, None, {}                             # sides per scale and network; design inputs per network, set and tile


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def array(net, c, s, b, d, e):
    """Array d of a tile with the scale c. Step of the data columns and probe input are those of c = 1. The checksum converter has the full scale of the data
    columns, or a larger one if the largest checksum output for the design inputs or for the probe asks for it. Also returns the ratio of the two full scales."""
    A, X, rng, fp = _S[c][net].array(s, b, d)
    if c != 1 and net == "resnet":
        one = _S[1][net].array(s, b, d)[0]
        A.q, A.p = one.q, one.p
    fs = A.q * 2 ** (A.e.adc_bits_data - 1)
    wide = max(1.0, e.margin * float(np.abs(_X0[net][s, b] @ A.U).max()) / fs, float(np.abs(A.p @ A.U).max()) / (e.probe_range * fs)) if c != 1 else 1.0
    A.stp *= wide
    return A, X, rng, fp, wide


def law_of(net, c, b, A, W):
    """The variance law of the tile for this scale, with the rounding of its checksum converter; draws of E17.2 and E18."""
    S = _S[c][net]
    make, draws, seed = (band.Law, E2.law_draws, E2.seed_base) if net == "resnet" else (e18.Law, C18.law_draws, C18.seed_base)
    law = make(W, A.p, A.q, _LAW, AGES, draws, S.e14, S.e15, E9Config(), (seed, 5, b))
    law.q2 = A.q ** 2 * (A.stp ** 2 + A.lam ** 2 * A.m) / 12.0
    return law


def job(net, c, s, b, chips, e):
    """Development arrays: window sums of the healthy groups at t0 over their width. Evaluation: the same at every age over the width of t0, with every fault the
    group that holds it, the mean squares of the test inferences, the factor of the law, and how often codes lie at the end of the range."""
    S = _S[c][net]
    ages, w, out, law = e.t if s else (1.0,), S.e15.window, [], None
    name, r0, c0, n = S.blocks[s][b]
    W = S.D.V[name][r0:r0 + 128, c0:c0 + n].astype(np.float64)
    for d in range(chips):
        A, X, rng, fp, wide = array(net, c, s, b, d, e)
        K, s0 = A.K, None
        end = lambda ck: np.array([np.sum((ck <= -512) | (ck >= 511)), ck.size])  # noqa: E731
        r = {"wide": wide, "clipped": float((np.abs(A.lam * W.reshape(A.R, K, A.m).sum(axis=2)) > 1.0).mean()), "ends": np.zeros((len(ages), 3, 2), np.int64)}
        rows = {k: [] for k in ("healthy", "faulty", "ms", "rho")}
        if s:
            law = law or law_of(net, c, b, A, W)
            v0 = law.variance(X("store", 0), 0, True if net == "resnet" else S.o)
        for ti, t in enumerate(ages):
            i = AGES.index(t)
            A.rng = np.random.default_rng(rng(i))
            Xs = X("store", i)
            k, states = S.renew(A, i, t, Xs)
            ms = k["all"][band.OI[S.o] if net == "resnet" else S.o]
            s0 = band.shrunk(ms) if s0 is None else s0
            if net == "vit":
                A.state(2 + 2 * i)
            R, U = A.read(t), X("use", i)
            cs, sums, cd, ck, _ = A.healthy(U, R, False)
            a = S.factor(U, A)[:, None]
            rows["healthy"].append(e17.three((cs - sums - a * k["P"][None]) / s0, w)[..., :2])
            r["ends"][ti] = end(A.healthy(A.p[None], states[0], False)[3]), end(A.healthy(Xs[S.e15.n_learn:], states[1], False)[3]), end(ck)
            if not s:
                continue
            rows["ms"].append(ms)
            rows["rho"].append(math.sqrt(law.variance(Xs, i, True if net == "resnet" else S.o) / v0))
            g, one = fp["g"], []
            for f in FAULTS:
                _, cg, sg = A.group(U, R, f, fp, cd, ck, None)
                one.append(e17.three((cg - sg - a * k["P"][g]) / s0[g], w)[:, 0, :2])
            rows["faulty"].append(np.stack(one, axis=1))
        r.update({k: np.array(v, np.float32 if k in ("healthy", "faulty") else float) for k, v in rows.items() if v})
        out.append(r)
    rec = {k: np.stack([o[k] for o in out], axis=1 if np.ndim(out[0][k]) else 0) for k in out[0]}      # ages x chips x ..
    return {**rec, "group": np.array([S.array(s, b, d)[3]["g"] for d in range(chips)])} if s else rec


def worker(arg):
    net, c, s, b, chips, e, run_dir = arg
    out = run_dir / "records" / f"{net}_c{c}_{'use' if s else 'dev'}_{b}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = job(net, c, s, b, chips, e)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def design_inputs(D, blocks, e):
    """Inputs of every tile of the transformer from the images that set the ranges of the converters, in the network without devices: 512 tokens per tile."""
    out = {}
    for s, v in enumerate(blocks):
        pos = e17.positions(D, v, (e.seed_base, 6, s), (512, 1), len(D.images["cal"]))
        out.update({(s, b): x / 127.0 for b, x in enumerate(e18.run_images(D, D.images["cal"], v, pos)[0])})
    return out


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def table_job(net, c, on, e, J, run_dir):
    """All rows of a network and scale, and the replicates that the claims need."""
    T, _ = e1718.weights(net, on, e, J)
    rows, V = {k: [] for k in ("range", "limits", "rates", "detection", "nine")}, {}
    dev, R = [np.load(run_dir / "records" / f"{net}_c{c}_dev_{b}.npz") for b in range(len(T.sd))], [dict(np.load(run_dir / "records" / f"{net}_c{c}_use_{b}.npz")) for b in on]
    cal, L = [z["healthy"][0] for z in dev], {}
    for name, share in SHARES.items():
        L[name] = np.full((len(T.Wd), len(on), 3), np.inf)
        for p in T.stages:
            ids = np.nonzero(T.sd == p)[0]
            own = np.concatenate([np.full(cal[i][..., 0].size, i) for i in ids])
            for j in (0, 1):
                L[name][:, T.su == p, j] = e17.weighted_quantile(np.concatenate([cal[i][..., j].ravel() for i in ids]), own, T.Wd, 1.0 - share)[:, None]
            rows["limits"].append({"network": net, "scale": c, "limits": name, "part": p, **dict(zip(("running_sum", "sum_of_squares"), L[name][0, T.su == p][0]))})

    def put(name, key, v, col):
        rows[name].append({**key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})
        if name == "detection" and key["fault"] == LOSES:
            V[tuple(key.values())] = v
    for width in WIDTHS:
        for ti, t in enumerate(e.t):
            q = [e1710.width_of(width, z["ms"][ti], z["ms"][0], z["rho"][ti]) for z in R]
            H = [e1710.scaled(z["healthy"][ti], np.broadcast_to(v[:, None], z["healthy"][ti].shape[:-1])) for z, v in zip(R, q)]
            F = [e1710.scaled(z["faulty"][ti], np.broadcast_to(v[np.arange(len(v)), z["group"]][:, None, None], z["faulty"][ti].shape[:-1])) for z, v in zip(R, q)]
            e1710.evaluate(T, L, H, F, e, put, {"network": net, "scale": c, "width": width, "t_rel": t}, V)
    for p in T.stages:
        z = [r for r, x in zip(R, T.su) if x == p]
        clip, wide = np.array([r["clipped"][0] for r in z]), np.array([r["wide"][0] for r in z])
        row = {"network": net, "scale": c, "part": p, "tiles": len(z), "checksum_values_clipped": float(clip.mean()), "largest_tile": float(clip.max()), "tiles_with_wider_range": float((wide > 1).mean()), "largest_full_scale_over_data": float(wide.max())}
        for ti, t in enumerate(e.t):
            for j, what in enumerate(("probe", "test", "use")):
                n = sum(r["ends"][ti, :, j].sum(axis=0) for r in z)
                row[f"codes_at_end_{what}_{t:g}"] = float(n[0] / n[1])
        rows["range"].append(row)
    return {"rows": np.array(json.dumps(rows)), **{"|".join(map(str, k)): v for k, v in V.items()}}


def table_worker(arg):
    net, c, on, e, J, run_dir = arg
    out = run_dir / "records" / f"table_{net}_c{c}.npz"
    if out.exists():
        return out.stem, 0.0
    t0, tmp = time.perf_counter(), out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **table_job(net, c, on, e, J, run_dir))
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def compare(net, on, chips, dev_chips, e, run_dir):
    """R0: scale 1 against the windows, mean squares and factors of the law of E17, E17.2, E17.6 and E18."""
    off, at = [0.0, 0.0, 0.0, 0.0], [AGES.index(t) for t in e.t]
    for b in on:
        z, o = np.load(run_dir / "records" / f"{net}_c1_use_{b}.npz"), e1715.records(_S[1][net], b, chips)
        off = [max(off[0], float(np.abs(z["healthy"] - o["healthy"][at]).max())), max(off[1], float(np.abs(z["faulty"][:, :, :, :len(FAULTS_15)] - o["faulty"][at]).max())), max(off[2], float(np.abs(z["ms"] / o["ms"][at] - 1).max())), max(off[3], float(np.abs(z["rho"] / o["rho"][at] - 1).max()))]
    x = np.load(run_dir / "records" / f"{net}_c1_dev_0.npz")["healthy"][0]
    y = np.load(ROOT / E17_RUN / "records" / "cal_0.npz")["cal"][[a[0] for a in e17.ARMS].index(e17.MAIN_ARM), e17.NAMES.index("p1_shrunk")][..., :2] if net == "resnet" else np.load(ROOT / E18_RUN / "records" / "dev_0.npz")["healthy"][_S[1][net].o, 0]
    return off + [float(np.abs(x - y[:dev_chips]).max())]


def main() -> int:
    global _LAW
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.19")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = dataclasses.replace(E1719Config(), **({"n_boot": 100, "workers": 1, "t": (1.0, 1e4)} if args.smoke else {}))
    runs = [ROOT / r for r in (E17_RUN, E172_RUN, E176_RUN, E18_RUN)]
    plan3 = plan17(runs[0])
    own = ("E17.19/E17_19_checksum_scale.py", "E17.19/E17_19_config.py", "E17.19/E17_19_protocol.md", "E17.19/independent/e1719_check.py", "E17.18/E17_18_shared_check.py", "E17.18/E17_18_config.py", "E17.15/E17_15_test_inferences.py", "E17.15/E17_15_config.py",
           "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.7/E17_7_tile_median.py", "E17.10/E17_10_renewal_interval.py", "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py",
           "E14.4/E14_4_costly_faults.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs] + [runs[0] / "partial" / "design.npz", runs[0] / "partial" / "blocks.json"] + [p for r in runs[1:3] for p in sorted((r / "partial").glob("chip_*.npz"))]
                           + [p for r in runs[1:] for p in sorted((r / "records").glob("*.npz"))] + sorted((runs[0] / "partial").glob("dev_*.npz")) + sorted((runs[0] / "records").glob("cal_*.npz")) + sorted((runs[3] / "partial").glob("use_*.npz"))
                           + sorted((runs[3] / "partial").glob("dev_*.npz")) + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values() and not args.smoke:
        print("E17.19: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_19": dataclasses.asdict(e), "e18": dataclasses.asdict(C18), "corr": e1715.CORR, "runs": [E17_RUN, E172_RUN, E176_RUN, E18_RUN], "scales": SCALES, "widths": WIDTHS, "shares": SHARES, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(SCALES)} scales, {len(FAULTS)} faults, {len(e.t)} ages, both networks")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((runs[0] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    e18._LIB = e18.compiled()
    e17c, e15, e14 = plan3
    D17, D18 = e17.Design(e17c, e14, e15), e18.Design(C18, e14, e15)
    band._D, e18._D = D17, D18
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(AGES))
    _LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    blocks = {"resnet": [[tuple(b) for b in J["blocks"][k]] for k in ("dev", "use")], "vit": list(D18.tiles())}
    for c in SCALES:
        p = (e17c, e15, dataclasses.replace(e14, c=c))
        _S[c] = {n: e1715.Side(n, D, *blocks[n], p) for n, D in (("resnet", D17), ("vit", D18))}
    e1718._S.update(_S[1])
    z = np.load(runs[0] / "partial" / "design.npz")
    _X0.update({"resnet": {(s, b): z[f"{k}{b}"] / 255.0 for s, k in enumerate(("dev", "use")) for b in range(len(blocks["resnet"][s]))}, "vit": design_inputs(D18, blocks["vit"], e)})
    ids = {n: [b for b in range(len(blocks[n][1])) if not args.smoke or b % 10 == 0] for n in NETS}
    nc, nd = {n: 1 if args.smoke else _S[1][n].chips[1] for n in NETS}, {n: 2 if args.smoke else _S[1][n].chips[0] for n in NETS}
    log.info("networks, law and design inputs ready: %s (%.0f s)", ", ".join(f"{len(ids[n])} tiles x {nc[n]} chips of the {n}" for n in NETS), time.perf_counter() - t0)
    pooled([(n, c, 0, b, nd[n], e, run_dir) for n in NETS for c in SCALES for b in range(len(blocks[n][0]))] + [(n, c, 1, b, nc[n], e, run_dir) for n in NETS for c in SCALES for b in ids[n]], e, log, t0, worker)
    for n in NETS:
        log.info("R0: scale 1 of the %s against the earlier runs, largest difference: windows %.1e, with a fault %.1e, mean squares (relative) %.1e, factor of the law (relative) %.1e, development arrays of a tile %.1e", n, *compare(n, ids[n], nc[n], nd[n], e, run_dir))
    a, b = job("resnet", 3, 1, ids["resnet"][0], nc["resnet"], e), np.load(run_dir / "records" / f"resnet_c3_use_{ids['resnet'][0]}.npz")
    log.info("R2: one tile with the scale 3 computed again, every record equal: %s", all(np.array_equal(a[k], b[k]) for k in b))
    pooled([(n, c, ids[n], e, J, run_dir) for n in NETS for c in SCALES], e, log, t0, table_worker)
    rows, V = {k: [] for k in ("range", "limits", "rates", "detection", "nine")}, {}
    for n in NETS:
        for c in SCALES:
            z = np.load(run_dir / "records" / f"table_{n}_c{c}.npz")
            V.update({tuple(k.split("|")): z[k] for k in z.files if k != "rows"})
            for k, v in json.loads(str(z["rows"])).items():
                rows[k] += v
    G = lambda n, c, t, limits, what: V[n, str(c), "law", str(t), limits, what]  # noqa: E731
    at = f"law, t/t0 = {e.t_primary:g}"
    claims = [(f"{n}: nine faults at {e.alpha_window:.0%} of the healthy windows, scale {c} minus 1, {at}", G(n, c, e.t_primary, "matched", "nine") - G(n, 1, e.t_primary, "matched", "nine")) for c in (2, 3) for n in NETS]
    claims += [(f"{n}: healthy windows reported over the network, scale 3, law, limits quarter, largest of the ages, minus {e.level_kept:g}", np.max([G(n, 3, t, "quarter", "rate") for t in e.t], axis=0) - e.level_kept) for n in NETS]
    claims += [(f"{n}: checksum device stuck at {e.alpha_window:.0%} of the healthy windows, scale 2 minus 1, {at}", G(n, 2, e.t_primary, "matched", LOSES) - G(n, 1, e.t_primary, "matched", LOSES)) for n in NETS]
    rows["primary"] = e1710.claims_table(claims, e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    for name in ("range", "rates", "nine", "primary"):
        for r in rows[name]:
            if name in ("range", "primary") or (r["width"] == "law" and (r.get("part", "network") == "network") and r["limits"] != "full"):
                log.info("%s: %s", name, ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
