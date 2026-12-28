#!/usr/bin/env python3
"""E14.9: accuracy lost when one bit of a data converter is inverted for 1, 10 or 100 inputs, or for a whole image, in the running network.

Run from the project root:

    python experiments/E14.9/E14_9_transient_cost.py              (full run)
    python experiments/E14.9/E14_9_transient_cost.py --smoke      (pipeline check: every sixth tile, one chip, 40 images)
    python experiments/E14.9/E14_9_transient_cost.py --resume results/E14.9/<runstamp>

Needs the runs of E17 (partial/blocks.json), E17.2 and E17.6 (partial/), and a C compiler. Outputs per run: results/E14.9/<runstamp>/{config.json,
effect.csv, sites.csv, accuracy.csv, primary.csv, partial/*.npz}, logs/E14.9/E14.9_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the stored input codes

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
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
import E14_7_accuracy_cost as e147  # noqa: E402
from E17_config import STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
from E14_9_config import BITS, E172_RUN, E176_RUN, E17_RUN, LENGTHS, E149Config  # noqa: E402

EXP, CASES = "E14.9", [(b, n) for b in BITS for n in LENGTHS]


def inverted(code, b):
    """Two's complement codes of eight bits with bit b inverted."""
    u = (code & 255) ^ (1 << b)
    return np.where(u > 127, u - 256, u)


def spans(shape, n, seq):
    """Images x positions with n consecutive inputs marked, in the order in which a tile sees the positions of an image."""
    N, P = shape[0], int(np.prod(shape[1:3]))
    if n == 0 or n >= P:
        return np.ones(shape[:3], bool)
    a = np.random.default_rng(np.random.SeedSequence(seq)).integers(0, P - n + 1, N)
    i = np.arange(P)
    return ((i >= a[:, None]) & (i < a[:, None] + n)).reshape(shape[:3])


def lead(z, y):
    """Score of the right class above the best of the others."""
    right = np.take_along_axis(z, np.broadcast_to(y.astype(int)[..., None], (*z.shape[:-1], 1)), -1)[..., 0]
    return (right - np.where(np.arange(z.shape[-1]) == y[:, None], -np.inf, z).max(axis=-1)).astype(np.float32)


def batch_job(c, k, tiles, blocks, e, e17c):
    """Right or wrong for one batch of images, without an error and with every case at the site of every tile, one at a time."""
    D = e147._D
    idx = D.images["use"][1][k * e.batch:(k + 1) * e.batch]
    chip = e147.Chip(D, MODELS[D.e14.model], (e17c.seed_base, 9, 1, c))
    chip.set(e.t, E172Config().t.index(e.t))
    x, keep, m = np.ascontiguousarray(D.x(idx).transpose(0, 2, 3, 1)), {}, D.e14.m
    y, free = D.T["y"][idx].astype(np.int8), chip.whole(x, keep)
    out, size = np.zeros((len(tiles), len(CASES), *free.shape), np.float32), np.zeros((len(tiles), len(CASES)))
    twice = (10 * c + k) % len(tiles)
    for ti, bi in enumerate(tiles):
        name, r0, c0, _ = blocks[bi]
        p, part = name.rsplit(".", 1)
        fp, inp = e147.site(bi, c, blocks, e17c, D.e14), np.maximum(keep[p]["conv1"], 0) if part == "conv2" else keep[p]["x"]
        col = slice(c0 + fp["g"] * m + fp["j1"], c0 + fp["g"] * m + fp["j1"] + 1)
        q = chip.q[name][r0 // 128, col]
        code = np.clip(np.rint(chip.sums(name, inp, r0, chip.G[name][0][r0:r0 + 128, col]) / q), -128, 127).astype(np.int32)
        for ci, (b, n) in enumerate(CASES):
            on = spans(code.shape, n, (e.seed_base, 1, bi, c, k, LENGTHS.index(n)))[..., None]
            d = ((inverted(code, b) - code) * on * q * chip.scale[name][col]).astype(np.float32)
            out[ti, ci], size[ti, ci] = chip.from_layer(name, (col, d), keep), on.sum(axis=(1, 2, 3)).mean()
            if ti == twice and ci == 0:
                same = np.array_equal(chip.whole(x, None, (name, col, d)), out[ti, ci])
    return {"ref": free.argmax(axis=-1).astype(np.int8), "pred": out.argmax(axis=-1).astype(np.int8), "label": y, "inputs": size, "ref_lead": lead(free, y), "lead": lead(out, y), "whole": np.array([twice, same], np.int32)}


def worker(arg):
    c, k, *rest, run_dir = arg
    out = run_dir / "partial" / f"use_{c}_{k}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = batch_job(c, k, *rest)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def tables(run_dir, e, blocks, tiles, J, hw, n_batch):
    chips = [e.first_chip + d for d in range(e.chips)]
    Z = [[np.load(run_dir / "partial" / f"use_{c}_{k}.npz") for k in range(n_batch)] for c in chips]
    ref, lab = (np.stack([np.concatenate([z[x] for z in v]) for v in Z]) for x in ("ref", "label"))                       # chips x images
    pred, size = np.stack([np.concatenate([z["pred"] for z in v], axis=-1) for v in Z], axis=2), np.mean([[z["inputs"] for z in v] for v in Z], axis=(0, 1))
    lead0, lead1 = np.stack([np.concatenate([z["ref_lead"] for z in v]) for v in Z]), np.stack([np.concatenate([z["lead"] for z in v], axis=-1) for v in Z], axis=2)
    right = ref == lab
    lost, won, moved = right & (pred != lab), ~right & (pred == lab), pred != ref                                         # tiles x cases x chips x images
    layer = [blocks[b][0] for b in tiles]
    st, pos = np.array([n.split(".")[0] for n in layer]), np.array([int(np.prod(hw[n])) for n in layer])
    # an error may hit any tile (tiles), or any conversion (conversions): a tile counts by the inputs it sees per image
    tw = np.array([J["tiles"][n] / layer.count(n) for n in layer])
    W, I = e17.resamples(st, e.n_boot, [e.seed_base, 11]).astype(float), np.random.default_rng(np.random.SeedSequence([e.seed_base, 12])).multinomial(ref.shape[1], np.full(ref.shape[1], 1.0 / ref.shape[1]), e.n_boot)
    I, rows, V = np.r_[np.ones((1, ref.shape[1])), I] / ref.shape[1], [], {}  # noqa: E741
    mean = lambda x: 100.0 * I @ x.mean(axis=1, dtype=np.float64).T  # noqa: E731  points: replicates x tiles
    val = lambda k, v: dict(zip((k, f"{k}_lo", f"{k}_hi"), e17.interval(v, e.level)))  # noqa: E731
    for ci, (b, n) in enumerate(CASES):
        L, G, M, A = *(mean(x[:, ci]) for x in (lost, won, moved)), mean(lead1[:, ci] - lead0) / 100.0
        events = np.maximum(1.0, n / pos) if n else np.ones(len(pos))                                                     # images that an error of n inputs reaches
        for scale, w in (("tiles", tw), ("conversions", tw * pos)):
            for part in ("network", *[s for s in STAGES if s in set(st)]):
                v = W * w * ((st == part) if part != "network" else 1.0)
                f = lambda x: (v * x).sum(axis=1) / v.sum(axis=1)  # noqa: E731,B023
                V[b, n, scale, part] = f(L - G)
                on = v[0] > 0
                rows.append({"bit": b, "inputs": n or "image", "scale": scale, "part": part, "inputs_with_the_error_per_image": float((v[0] * size[:, ci]).sum() / v[0].sum()), **val("loss", V[b, n, scale, part]), **val("right_to_wrong", f(L)),
                             **val("wrong_to_right", f(G)), **val("classes_changed", f(M)), **val("change_of_lead", f(A)), **val("images_lost_per_100_errors", f((L - G) * events)), "right_to_wrong_images": int(lost[on, ci].sum()),
                             "wrong_to_right_images": int(won[on, ci].sum()), "pairs": int(on.sum()) * ref.size, "bound_without_an_event": float(300.0 * (v[0] / v[0].sum()).max() / ref.size)})
    T = lambda b, n: V[b, n, "tiles", "network"]  # noqa: E731
    claims = [(f"loss of an image with bit 7 inverted for {n or 'all'} input{'s' if n != 1 else ''}, points", T(7, n)) for n in LENGTHS] + [("the same, bit 7 minus bit 6, all inputs", T(7, 0) - T(6, 0))]
    p, prim = [e17.p_value(np.round(v, 9)) for _, v in claims], []
    for i, ((what, v), a, h) in enumerate(zip(claims, p, net14.holm(p))):
        m, lo, hi = e17.interval(v, e.level)
        prim.append({"id": f"P{i + 1}", "claim": what, "estimate": m, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": h})
    sites = [{"tile": tiles[t], "layer": layer[t], "chip": chips[d], "bit": b, "inputs": n or "image", "right_to_wrong": int(lost[t, ci, d].sum()), "wrong_to_right": int(won[t, ci, d].sum())}
             for t in range(len(tiles)) for d in range(len(chips)) for ci, (b, n) in enumerate(CASES)]
    acc = [{"chip": c, "images": ref.shape[1], "right_without_an_error": int(right[d].sum()), "mean_lead": float(lead0[d].mean())} for d, c in enumerate(chips)]
    for name, r in (("effect", rows), ("sites", sites), ("accuracy", acc), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", r)
    return rows, prim, ref


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E14.9")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, runs = E149Config(), {"E17": ROOT / E17_RUN, "E17.2": ROOT / E172_RUN, "E17.6": ROOT / E176_RUN}
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261359, chips=1, images=40, batch=20, n_boot=100)
    e17c, e15, e14 = plan17(runs["E17"])
    own = ("E14.9/E14_9_transient_cost.py", "E14.9/E14_9_config.py", "E14.9/E14_9_protocol.md", "E14.9/independent/e149_check.py", "E14.7/E14_7_accuracy_cost.py", "E14.7/E14_7_config.py", "E14.7/E14_7_layer.c", "E17.2/E17_2_config.py",
           "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs.values()])
    missing = [k for k, v in h0.items() if v is None]
    if missing and not args.smoke:
        print("E14.9: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    n_batch = e.images // e.batch
    plan = json.loads(json.dumps({"e14_9": dataclasses.asdict(e), "runs": {k: v.name for k, v in runs.items()}, "bits": BITS, "lengths": LENGTHS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CASES)} errors, {e.chips} chips, {n_batch * e.batch} images")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = [tuple(b) for b in J["blocks"]["use"]]
    tiles = [b for b in range(len(use)) if not args.smoke or b % 6 == 0]
    e147._D, e147._LIB = e17.Design(e17c, e14, e15), e147.compiled()
    log.info("network ready (%.0f s)", time.perf_counter() - t0)
    pooled([(e.first_chip + d, k, tiles, use, e, e17c, run_dir) for k in range(n_batch) for d in range(e.chips)], e, log, t0, worker)
    rows, prim, ref = tables(run_dir, e, use, tiles, J, e147._D.hw, n_batch)
    ti = E172Config().t.index(e.t)
    old = np.stack([np.load(runs["E17.2" if c < 16 else "E17.6"] / "partial" / f"chip_{c}.npz")[f"pred_{ti}"][:ref.shape[1]] for c in range(e.first_chip, e.first_chip + e.chips)])
    log.info("R0: images whose class without an error differs from E17.2 and E17.6: %d of %d", int((old != ref).sum()), ref.size)
    w = [np.load(p)["whole"][1] for p in sorted((run_dir / "partial").glob("use_*.npz"))]
    log.info("R1: whole pass with an error equal to the pass resumed at its layer: %d of %d batches", int(sum(w)), len(w))
    first, again = np.load(run_dir / "partial" / f"use_{e.first_chip}_0.npz"), batch_job(e.first_chip, 0, tiles, use, e, e17c)
    log.info("R2: first batch computed again, every record equal: %s", all(np.array_equal(v, first[k]) for k, v in again.items()))
    for r in rows:
        if r["part"] == "network":
            log.info("bit %d, %s inputs, by %s: loss %.4f points (%.4f to %.4f), classes changed %.4f %%, images lost per 100 errors %.4f", r["bit"], r["inputs"], r["scale"], r["loss"], r["loss_lo"], r["loss_hi"], r["classes_changed"], r["images_lost_per_100_errors"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
