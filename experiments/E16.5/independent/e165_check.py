#!/usr/bin/env python3
"""Independent check of an E16.5 run, written from experiments/E16.5/E16_5_protocol.md and the plan; the experiment code is not used.
Network and chips are those of the check of E17, arrays under a condition those of the checks of E16.1 and E16.2; the variance law of the
other devices is integrated with the moments of the check of E16.3.

  A  hashed inputs of the run; its plan against the protocol; shape of the records
  B  input codes of the changed images on one chip at the last age, images that cover every tile. Rounding can move a sum at the edge between
     two codes, and every later layer passes the step on: the same comparison between two orders of summation of this check is printed beside it
     development arrays of the two other device models, every tile and chip
     tiles of every stage (--tiles per stage), one chip each, every condition and age: window sums, mean squares, shares with every fault
     under every setting, widths of the law of the other devices on every chip. A value may differ only where a sum lies at such an edge
     every tile: width of the law, `base` against the records of E17 and E17.2, renewals that a condition leaves as they are
  C  every table from the records, with intervals, p values and verdicts. A window within rounding of its limit can fall to either side;
     where a table differs, it has to lie between the shares with every limit raised and lowered by that much, and these values are counted

    python experiments/E16.5/independent/e165_check.py --run results/E16.5/<runstamp> [--tiles 2]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"                                  # one code path of the matrix library, as in the run

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E16", "E16.1", "E16.2", "E16.3", "E9")]
import e17_check as c17  # noqa: E402
from e17_check import GMIN, M, draws, line, ss, table  # noqa: E402
import e16_check as c16  # noqa: E402
import e161_check  # noqa: E402
import e162_check  # noqa: E402
from e163_check import moments  # noqa: E402
from e9_check import Device  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
ARRAYS = ["base", "hermes2", "pcmlike", "unconverged", "shared", "gain", "compress", "offset_05", "offset_05_zero", "warm_5_rescaled", "warm_10_rescaled", "warm_20_rescaled",
          "cold_10_rescaled", "cold_20_rescaled", "warm_20_renewed", "cold_20_renewed", "together"]
IMAGES = ["dim", "bright", "noisy", "repeat"]
CONVERTERS = ["noise_05", "noise_1", "noise_white", "line_5", "line_10", "ck_8", "ck_8_noise_05", "offset_noise", "offset_noise_16", "together"]
CASES = [["E16.1", i, x] for i, x in enumerate(ARRAYS + IMAGES)] + [["E16.2", i + 1, x] for i, x in enumerate(CONVERTERS)]
SHARES = {"full": 0.005, "half": 0.0025, "quarter": 0.00125}
SETTINGS = [[w, x] for w in ("law", "median", "capped", "measured", "constant") for x in SHARES] + [[w, x + "_own"] for w in ("law_own", "median", "constant") for x in SHARES]
OWN = [["E16.1", "hermes2", "hermes2"], ["E16.1", "pcmlike", "pcmlike"], ["E16.1", "together", "hermes2"]]
CLAIMS = [["E16.1", c, w, x] for c, w, x in (("hermes2", "median", "quarter"), ("shared", "median", "quarter"), ("cold_20_renewed", "median", "quarter"), ("together", "median", "quarter"),
                                             ("hermes2", "law_own", "quarter_own"), ("cold_20_renewed", "law", "quarter"), ("cold_20_rescaled", "median", "quarter"))]
FULL = {"seed_base": 20261350, "t": [1.0, 1e2, 1e4, 1e6], "chips": list(range(4, 13)), "n_boot": 1000}
ALWAYS = {"law_draws": 256, "level_kept": 0.01, "level": 0.95}
RUN178 = "20261227_1406"                                                     # the formal run of its protocol
FAULTS, MODELS, CENTRES, SUMS = c16.FAULTS, ["hermes2", "pcmlike"], ["probe", "zero"], ["running_sum", "sum_of_squares"]
AT = (1, 0)                                                                  # place of the two centres among the six statistics
NINE = [i for i, f in enumerate(FAULTS) if f == "data_line_open" or f.startswith("adc")]
AS_BASE = IMAGES + [x for x in ARRAYS if x.endswith("rescaled")]             # images and temperature change after the renewal

# ---- what may differ ----
HALF = 4.9e-4                     # half a step of a 16-bit float is at most 2^-11 of the value
TINY = 3.1e-8                     # and 2^-25 for the smallest
TOP = 6e4                         # the records end the sums here
EXACT, SINGLE = 1e-9, 1e-6        # 64 and 32 bits
LAW = 1e-4                        # two integrations of the law, as in the checks of E17.2 and E16.3: here over the stored values, there over a table
EDGE = 1e-9                       # a sum is at the edge between two codes if it is less than this from it, in steps
LIMIT = 3e-7                      # four roundings to 32 bits; a window that is no further from its limit can fall to either side
# Input codes of the images. Another order of the same sums in single precision moves some of the million sums of an image across an edge, and
# the later layers spread these steps. Two passes of this check, the second one with the opposite order of the rows and the converter steps set
# with other batches of the calibration images, differ in up to 5e-5, 3e-3, 3e-2 and 0.10 of the codes of the four stages, by up to 17 of 255
# steps and by 0.25 steps in the mean of a tile; for single images in up to 9e-4, 2e-2, 0.11 and 0.17, by 20 and by 0.54. With the image of
# another chip a third or more of the codes of a stage differ, by more than ten steps in the mean.
STEPS = {many: dict(zip(c17.STAGES, x)) for many, x in ((True, (3e-4, 6e-3, 5e-2, 0.15)), (False, (2e-3, 3e-2, 0.15, 0.25)))}
FAR, MEAN = 25, {True: 0.5, False: 1.0}

SEEN, plain_code = [], c16.to_code
own = lambda q: np.sqrt((q + q.mean(axis=-1, keepdims=True)) / 2)  # noqa: E731


def to_code(y, step, bits):
    """The converter of the earlier checks; keeps where a sum lies at an edge."""
    x = y / step
    e = (np.abs(x - np.floor(x) - 0.5) < EDGE) & (np.abs(x) < 1 << (bits - 1))
    if e.any():
        SEEN.append(e)
    return plain_code(y, step, bits)


c16.to_code = e162_check.to_code = to_code


def codes(z, t, b):
    """Input codes of a tile at an age, from the file of a change of the images."""
    return z[next(k for k in z.files if (float(k.split("_")[0]), int(k.split("_")[1])) == (t, b))]


def equal(what, mine, rec, tol, small=0.0, edge=False):
    """Values against those of the run, relative; a value that is not a number differs."""
    mine, rec = np.asarray(mine, float), np.asarray(rec, float)
    off = ~(np.abs(mine - rec) <= tol * np.abs(mine) + small)
    n = int((off & edge).sum())
    line(what, off.size, int(off.sum()) - n, f"[{n} from a sum at an edge]" if n else "")


def growth(w, ms, first, law, law_own, cap):
    """Width in use over that of t0; the last axis holds the groups."""
    one = np.ones(ms.shape)
    if w == "constant":
        return one
    if w == "measured":
        return own(ms) / own(first)
    med = one * np.median(np.sqrt(ms) / np.sqrt(first), axis=-1, keepdims=True)
    if w == "median":
        return med
    law = one * np.asarray(law_own if w == "law_own" else law)[..., None]
    return np.minimum(med, cap * law) if w == "capped" else law


def law_widths(dev, V, p, q, T, stores, n, seq):
    """Width of the law of a device model over that of t0, probe centre, inputs of the last renewal: age x chip."""
    (R, C), K = V.shape, V.shape[1] // M
    full = np.concatenate([V, np.clip(V.reshape(R, K, M).sum(axis=2) / M, -1, 1)], axis=1)
    tp, tn = GMIN + (1 - GMIN) * np.maximum(full, 0), GMIN + (1 - GMIN) * np.maximum(-full, 0)
    group = lambda y: y[..., C:] - y[..., :C].reshape(*y.shape[:-1], K, M).mean(axis=-1)  # noqa: E731
    move, out = np.zeros((len(T), n)), np.empty((len(T), len(stores)))
    for d in range(n):
        r1, r2 = [np.random.default_rng(x) for x in np.random.SeedSequence([*seq, d]).spawn(2)]
        z = r1.standard_normal((4,) + full.shape)
        cells = [(dev.program(tp, z[0]), dev.drift_nu(tp, z[2])), (dev.program(tn, z[1]), dev.drift_nu(tn, z[3]))]

        def probe(t):
            e = r2.standard_normal((2,) + full.shape)
            a, b = [dev.read(g, dev.drift(g, nu, t), t, e[i]) for i, (g, nu) in enumerate(cells)]
            return group(p @ (a - b))
        for i, t in enumerate(T):
            move[i, d] = np.mean((probe(t) - probe(max(t / 2, 1.0))) ** 2)
    for i, t in enumerate(T):
        m, v = moments(dev, full, t)
        mu, va = group(m), v[:, C:] + v[:, :C].reshape(R, K, M).sum(axis=2) / M ** 2
        for c, X in enumerate(stores):
            a = X[i].sum(axis=1) / p.sum()
            Z, a2 = X[i] - np.outer(a, p), np.mean(a ** 2)
            G = Z.T @ Z / len(Z)
            out[i, c] = np.mean(((G @ mu) * mu).sum(axis=0) + np.diag(G) @ va) + a2 * move[i].mean() + (1 + a2) * q ** 2 / 96
    return np.sqrt(out / out[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tiles", type=int, default=2, help="tiles rebuilt per stage")
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e16_5"]
    D = {k: REPO / "results" / k / v for k, v in P["runs"].items()}
    plans = {k: json.loads((v / "config.json").read_text(encoding="utf-8"))["plan"] for k, v in D.items()}
    p17, p161 = plans["E17"], plans["E16.1"]
    J = json.loads((D["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu, ids, T, chips, B = J["blocks"]["dev"], J["blocks"]["use"], P["tiles"], e["t"], e["chips"], e["n_boot"]
    s17, nl, runs = p17["e17"]["seed_base"], p17["e15"]["n_learn"], p17["e15"]["eval_runs"]
    main_arm, names17 = [x[0] for x in p17["arms"]].index("timed"), [x[0] for x in p17["rules"]]
    rule = [names17.index("p1_shrunk"), names17.index("none_shrunk")]                                    # of the two centres
    i17, i172 = [p17["e17"]["t"].index(t) for t in T], [plans["E17.2"]["e17_2"]["t"].index(t) for t in T]
    stage = [x[0].split(".")[0] for x in bu]
    # A
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
        line("A plan: seed, ages, chips, replicates, all tiles, the first one of every stage compared", 6, sum(e[k] != v for k, v in FULL.items()) + (ids != list(range(len(bu)))) + (P["compared"] != [stage.index(s) for s in c17.STAGES]))
    line("A plan: modelled arrays of the law, share that is kept, level", 3, sum(e[k] != v for k, v in ALWAYS.items()))
    line("A plan: conditions, settings, shares, own devices, claims, faults", 6, sum(P[k] != v for k, v in (("cases", CASES), ("settings", SETTINGS), ("shares", SHARES), ("own", OWN), ("claims", CLAIMS), ("faults", list(FAULTS)))))
    there = {k: [x[0] for x in plans[k]["conditions"]] + plans[k].get("images", []) for k in ("E16.1", "E16.2")}
    line("A plan: the conditions stand at these places in the plans of E16.1 and E16.2", len(CASES), sum(there[k][j] != x for k, j, x in CASES) + abs(sum(map(len, there.values())) - 1 - len(CASES)))
    line("A plan: earlier runs, those of E17.8", 5, sum(plans["E17.8"]["runs"].get(k) != v for k, v in P["runs"].items() if k != "E17.8") + (P["runs"]["E17.8"] != RUN178))
    x = table(D["E17.8"] / "references.csv")
    cap = {s: {float(r["cap"]) for r in x if r["stage"] == s} for s in c17.STAGES}
    line("A references.csv of E17.8: one cap per stage", len(cap), sum(len(v) != 1 for v in cap.values()))
    cap = {s: min(v) for s, v in cap.items()}
    R, nc, S, kinds = [], len(chips), len(SETTINGS), {x[1]: x[2] for x in OWN}
    used = lambda ci: [si for si, (_, x) in enumerate(SETTINGS) if not x.endswith("own") or (CASES[ci][0] == "E16.1" and CASES[ci][2] in kinds)]  # noqa: E731
    apply = np.array([[si in used(ci) for si in range(S)] for ci in range(len(CASES))])
    n = [0, 0]
    for b in ids:
        with np.load(run / "records" / f"tile_{b}.npz") as z:
            z, K = {k: z[k] for k in z.files}, bu[b][3] // M
        want = {"healthy": (len(CASES), len(T), nc, 80, K, 2, 2), "ms": (len(CASES), len(T), nc, 2, K), "first": (len(CASES), nc, 2, K), "faulty": (len(CASES), len(T), nc, S, len(FAULTS)),
                "law": (len(T), nc), "law_own": (len(MODELS), len(T), nc), "group": (nc,)}
        n[0] += sum(z[k].shape != v for k, v in want.items()) + int(not all(np.isfinite(z[k]).all() for k in want if k != "faulty")) + int((z["group"] != [c17.site(s17, b, c, 128, K)["g"] for c in chips]).sum())
        n[1] += int((np.isfinite(z["faulty"]) != apply[:, None, None, :, None]).sum())
        R.append(z)
    line("A records: one of every tile, shapes, finite values, group with the fault", len(ids), n[0])
    line("A records: shares with a fault under the settings that apply to the condition, and no others", sum(z["faulty"].size for z in R), n[1])
    # limits
    sd, stages = [x[0].split(".")[0] for x in bd], [s for s in c17.STAGES if s in {stage[b] for b in ids}]
    cal = {"hermes1": [], **{m: [] for m in MODELS}}
    for b in range(len(bd)):
        cal["hermes1"].append(np.load(D["E17"] / "records" / f"cal_{b}.npz")["cal"][main_arm, rule][..., :2])
        for m in MODELS:
            cal[m].append(np.load(run / "records" / f"{m}_{b}.npz")["cal"])
    Wd, L = draws(sd, B, e["seed_base"], 11, 0), {}
    for (m, v), (o, _), (j, _), s in ((x, y, z, s) for x in cal.items() for y in enumerate(CENTRES) for z in enumerate(SUMS) for s in stages):
        on = [b for b in range(len(bd)) if sd[b] == s]
        y, of = np.concatenate([v[b][o, ..., j].ravel() for b in on]), np.repeat(on, [v[b][o, ..., j].size for b in on])
        k = np.argsort(y, kind="stable")
        y, of = y[k], of[k]
        for r in range(B + 1):
            c = np.cumsum(Wd[r][of])
            for share, alpha in SHARES.items():
                # smallest value with at least 1 - alpha of the weight up to it
                L.setdefault((m, share, s, o), np.empty((B + 1, 2)))[r, j] = y[np.searchsorted(c, (1 - alpha) * c[-1] - 1e-9)]

    def which_limits(ci, si, s):
        w, x = SETTINGS[si]
        return kinds[CASES[ci][2]] if x.endswith("own") else "hermes1", x.split("_")[0], s, int(w == "constant")
    # B, images
    net = c17.Net()
    order, first_image, n_use = ss(20261236, 1).permutation(len(net.y)), p17["e17"]["first_image"] + p17["e17"]["n_store"], p17["e17"]["n_use"]
    use, G, s161 = order[first_image:first_image + n_use], c17.Ranges(net, order[:500], p17["e17"]["n_store"]), p161["e16_1"]["seed_base"]
    c, t, k, hw = chips[nc // 2], T[-1], i17[-1], {}
    gain, dev = c17.gain_of(G, c17.chip_state(net, (s17, 9, 1, c), max(t / 2, 1.0), 1 + 2 * k)), c17.chip_state(net, (s17, 9, 1, c), t, 2 + 2 * k)
    net.run(net.x(use[:1]), net.plain(lambda n, v: hw.setdefault(n, net.cols(n, v)[1:])))
    pos = [(ss(s161, 7, c, b).integers(0, n_use * hw[x[0]][0] * hw[x[0]][1] - runs[1] + 1, (runs[0], 1)) + np.arange(runs[1])).ravel() for b, x in enumerate(bu)]

    def turned(seen):
        """The layers of the chip with the rows of every tile summed in the opposite order."""
        def f(n, inp):
            seen(n, inp)
            u, h, w = net.cols(n, G.dac(n, inp))
            y = sum(c17.adc(u[:, r:r + 128][:, ::-1] @ dev[n][r:r + 128][::-1], G.q[n][i], 8) * G.q[n][i] for i, r in enumerate(range(0, u.shape[1], 128)))
            return (y * (gain[n] * G.a[n] * net.big[n] / (1 - GMIN))).astype(np.float32), h, w
        return f
    size = [hw[x[0]][0] * hw[x[0]][1] for x in bu]
    some = np.unique([p[runs[1] // 2] // n for p, n in zip(pos, size)])                                  # an image out of the middle of the first run of every tile
    for kind in IMAGES:
        idx = use[c:c + 1] if kind == "repeat" else use[some]                                            # the image with the number of the chip
        x = net.img[idx].astype(np.float32)
        x = x * np.float32({"dim": 0.7, "bright": 1.3}.get(kind, 1.0))
        if kind == "noisy":
            x = x + np.float32(25) * np.array([ss(s161, 8, i).standard_normal(x.shape[1:]) for i in idx], np.float32)
        x, got = ((np.clip(x, 0, 255) / 255.0 - net.mean) / net.std).transpose(0, 3, 1, 2).astype(np.float32), ({}, {})
        on = [np.full(p.size, True) if kind == "repeat" else np.isin(p // n, some) for p, n in zip(pos, size)]
        at = [p[o] % n + (0 if kind == "repeat" else np.searchsorted(some, p[o] // n) * n) for p, o, n in zip(pos, on, size)]
        for out, layers in zip(got, (lambda f: c17.analog(net, G, dev, gain, f), turned)):
            def tap(n, inp):
                for b in [b for b in range(len(bu)) if bu[b][0] == n]:
                    out[b] = np.rint(np.clip(net.cols(n, inp)[0][at[b], bu[b][1]:bu[b][1] + 128] / G.a[n], 0, 1) * 255)  # noqa: B023
            net.run(x, layers(tap))
        with np.load(run / "partial" / f"{kind}_{c}.npz") as z:
            d, d2 = [[np.abs(got[0][b] - y).ravel() for b, y in enumerate(v)] for v in ([codes(z, t, b)[on[b]] for b in range(len(bu))], [got[1][b] for b in range(len(bu))])]
        n, bad, note = 0, 0, []
        for s in c17.STAGES:
            y, y2 = [np.concatenate([v[b] for b in range(len(bu)) if stage[b] == s]) for v in (d, d2)]
            wrong = (y > 0).mean() > STEPS[len(idx) > 1][s] or y.max() > FAR or any(d[b].mean() > MEAN[len(idx) > 1] for b in range(len(bu)) if stage[b] == s)
            n, bad = n + y.size, bad + int((y > 0).sum()) * wrong
            note.append(f"{(y > 0).mean():.0e}, {y.max():.0f} ({(y2 > 0).mean():.0e}, {y2.max():.0f})")
        line(f"B chip {c}, t/t0 {t:g}, images {kind}: input codes of every tile", n, bad, f"[changed by rounding, share and most, by stage (two orders of summation here): {'; '.join(note)}]")
    # B, development arrays
    E15, E16, g_ref, des = c16.plan15.E15Config(), c16.plan_file.E16Config(), c16.E9Config().g_ref, np.load(D["E17"] / "partial" / "design.npz")
    n = {m: [0, 0] for m in MODELS}
    for d in range(p17["e17"]["dev_chips"]):
        with np.load(D["E17"] / "partial" / f"dev_{d}.npz") as U:
            for b, (ln, r0, c0, cb) in enumerate(bd):
                W, Xs, X = net.V[ln][r0:r0 + 128, c0:c0 + cb], U[f"store_0_{b}"] / 255.0, U[f"use_0_{b}"] / 255.0
                for m in MODELS:
                    A, gen = e161_check.Chip(W, des[f"dev{b}"] / 255.0, {"model": m, "noise_corr": (0.65, 0.0)}, E15, E16, c16.ss(s17, 1, 0, b, d), c16.ss(0), g_ref), ss(s17, 2, 0, b, d, 0)
                    k = A.renewal(1.0, Xs[:nl], Xs[nl:], False, gen)
                    six, (st, k) = A.six, A.working(1.0, Xs[:nl], Xs[nl:], k, gen)
                    h = A.after(X, *A.net(*A.out(X, st, False, None)[:2]), k, None)
                    mine, rec = np.array([c17.three(h[o] / own(six[o]))[..., :2] for o in AT]), cal[m][b][:, d]
                    n[m][0], n[m][1] = n[m][0] + mine.size, n[m][1] + (int((~(np.abs(mine - rec) <= SINGLE * mine)).sum()) if mine.shape == rec.shape else mine.size)
    for m, x in n.items():
        line(f"B development arrays of {m}, {len(bd)} tiles, {p17['e17']['dev_chips']} chips: window sums at t0, both centres", *x)
    # B, tiles

    def inputs(c, b, what, i):
        """Input codes of a tile on a chip: those of E17 up to chip 7, of E17.2 from there on."""
        key = c < 8, c
        if key not in files:
            files[key] = np.load(D["E17"] / "partial" / f"use_{c}.npz" if c < 8 else D["E17.2"] / "partial" / f"chip_{c}.npz")
        return files[key][f"{what}_{(i17 if c < 8 else i172)[i]}_{b}"] / 255.0

    def rebuild(b, c, lw, lo):
        """Every condition and age of a tile on a chip; lw, lo: widths of the laws at this chip."""
        ln, r0, c0, cb = bu[b]
        W, Xd, K, f = net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, cb // M, c17.site(s17, b, c, 128, cb // M)
        g, shape = f["g"], (len(CASES), len(T))
        sums, ms, first, hit = np.empty((*shape, 80, K, 2, 2)), np.empty((*shape, 2, K)), np.empty((len(CASES), 2, K)), np.full((3, *shape, S, len(FAULTS)), np.nan)
        e_ms, e_sum, e_hit = np.zeros(shape, bool), np.zeros((*shape, 80, K), bool), np.zeros(shape, bool)
        for ci, (r, j, name) in enumerate(CASES):
            Z = np.load(run / "partial" / f"{name}_{c}.npz") if name in IMAGES else None
            j = 0 if name in IMAGES else j                                                              # the arrays of `base`
            cond = {k: tuple(v) if isinstance(v, list) else v for k, v in plans[r]["conditions"][j][1].items()}
            A = {"E16.1": e161_check, "E16.2": e162_check}[r].Chip(W, Xd, cond, E15, E16, c16.ss(s17, 1, 1, b, c), c16.ss(plans[r][r.lower().replace(".", "_")]["seed_base"], 1, b, c, j), g_ref)
            for i, t in enumerate(T):
                SEEN.clear()
                gen, Xs, X = ss(s17, 2, 1, b, c, i17[i]), inputs(c, b, "store", i), inputs(c, b, "use", i) if Z is None else codes(Z, t, b) / 255.0
                k = A.renewal(max(t / 2, 1.0), Xs[:nl], Xs[nl:], False, gen)
                six = A.six
                if i == 0:
                    first[ci] = six[list(AT)]
                st, k = A.working(t, Xs[:nl], Xs[nl:], k, gen)
                ms[ci, i] = (A.six if cond.get("renew") else six)[list(AT)]
                e_ms[ci, i] = bool(SEEN) or e_ms[ci, 0]                                                  # what t0 sets, every later age contains
                SEEN.clear()
                cd, ck, z = A.out(X, st, False, None)
                for y in SEEN:
                    y = y.reshape(80, 100, K, -1).any(axis=(1, 3))
                    e_sum[ci, i] |= y
                sick = A.broken(X, st, False, z, cd, ck, (g, f["i1"], f["j1"], f["i8"], f["j8"], f["pol"]))
                e_hit[ci, i] = bool(SEEN) or e_ms[ci, i]
                h, bad, s0 = A.after(X, *A.net(cd, ck), k, None), A.after(X, *sick, k, g), own(first[ci])
                sums[ci, i] = np.stack([c17.three(h[o] / s0[oi])[..., :2] for oi, o in enumerate(AT)], axis=-2)
                bad = [c17.three(bad[o] / s0[oi, g])[..., :2] for oi, o in enumerate(AT)]
                for si in used(ci):
                    w = growth(SETTINGS[si][0], ms[ci, i, 0], first[ci, 0], lw[i], lo[MODELS.index(kinds[name]), i] if name in kinds else None, cap[stage[b]])[g]
                    y, lim = bad[int(SETTINGS[si][0] == "constant")] / np.array([w, w * w]), L[which_limits(ci, si, stage[b])][0]
                    hit[:, ci, i, si] = [(y > lim * near).any(axis=-1).mean(axis=0) for near in (1 + LIMIT, 1, 1 - LIMIT)]
                A.dT, A.sc = 0.0, 1.0
        return sums, ms, first, hit, e_sum | e_ms[..., None, None], e_ms, e_hit
    files, rho = {}, []
    for b in ids:
        with np.load(D["E17.2"] / "records" / f"law_{b}.npz") as x, np.load(D["E17.2"] / "records" / f"tile_{b}.npz") as y:
            x, y = x["rho17"][main_arm][1, 1], y["rho"][1, 1]
            rho.append(np.array([x[i17, c] if c < 8 else y[i172, c - 8] for c in chips]).T)
    todo = []
    for s in stages:
        on = [m for m, b in enumerate(ids) if stage[b] == s]
        k = min(a_.tiles, len(on))
        todo += [on[(2 * x + 1) * len(on) // (2 * k)] for x in range(k)]
    for n, m in enumerate(todo):
        b, d, z = ids[m], n * (nc // 2) % nc, R[m]
        what, (ln, r0, c0, cb) = f"B tile {b} ({bu[b][0]}), chip {chips[d]}", bu[b]
        V, one = net.V[ln][r0:r0 + 128, c0:c0 + cb], c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, (s17, 1, 1, b, 0))
        lo = np.array([law_widths(Device(x), V, one.p, one.q, T, [[inputs(c, b, "store", i) for i in range(len(T))] for c in chips], ALWAYS["law_draws"], (e["seed_base"], 5, b, mi)) for mi, x in enumerate(MODELS)])
        equal(f"B tile {b} ({bu[b][0]}), every chip: widths of the law of {' and '.join(MODELS)}", lo, z["law_own"], LAW)
        sums, ms, first, hit, es, em, eh = rebuild(b, chips[d], rho[m][:, d], z["law_own"][:, :, d])       # the widths just compared: a share moves with a step of 1e-5 in them
        equal(f"{what}: window sums, every condition and age, both centres", np.minimum(sums, TOP), z["healthy"][:, :, d], HALF, TINY, es[..., None, None])
        equal(f"{what}: mean squares at the last renewal", ms, z["ms"][:, :, d], EXACT, 0, em[..., None, None])
        equal(f"{what}: mean squares at the renewal of t0", first, z["first"][:, d], EXACT, 0, em[:, 0, None, None])
        low, mid, high, rec = *hit[:, apply[:, None].repeat(len(T), axis=1)], z["faulty"][:, :, d][apply[:, None].repeat(len(T), axis=1)].astype(float)
        off, soft = ~((rec >= low - SINGLE) & (rec <= high + SINGLE)), np.repeat(eh[..., None], S, axis=-1)[apply[:, None].repeat(len(T), axis=1)][:, None]
        line(f"{what}: shares of the windows with a fault, every setting", rec.size, int((off & ~soft).sum()), f"[{int((~off & (np.abs(rec - mid) > SINGLE)).sum())} from a window at its limit, {int((off & soft).sum())} from a sum at an edge]")
    # B, every tile
    equal(f"B {len(ids)} tiles, every chip: widths of the law, those of E17.2", rho, [z["law"] for z in R], EXACT)
    n, k = [0, 0, 0, 0], [CASES.index(x) for x in CASES if x[0] == "E16.1" and x[2] in AS_BASE]
    renewed = [i for i, x in enumerate(CASES) if x[2].endswith("renewed") or x[2] == "together" and x[0] == "E16.1"]
    still = [i for i in range(len(CASES)) if i not in renewed]
    for m, b in enumerate(ids):
        z = R[m]
        pairs = [(z["ms"][k], z["ms"][:1]), (z["first"][k + renewed[:2]], z["first"][:1]), (z["ms"][still, 0], z["first"][still])]
        n = [n[0] + sum(x.size for x, _ in pairs), n[1] + sum(int((~(np.abs(x - y) <= EXACT * np.abs(y))).sum()) for x, y in pairs), *n[2:]]
        with np.load(D["E17"] / "records" / f"ev_{b}.npz") as x, np.load(D["E17.2"] / "records" / f"tile_{b}.npz") as y:
            x, y, y2 = x["healthy"][main_arm], y["healthy"], y["ms"]
        for d, c in enumerate(chips):
            for o in (0, 1):
                now, q, q0 = z["healthy"][0, :, d, ..., o, :].astype(float), z["ms"][0, :, d, o], z["first"][0, d, o]
                old = y[1 - o, i172, c - 8][..., :2].astype(float) if c >= 8 else np.minimum(x[rule[o]][i17, c][..., :2].astype(float) * (lambda w: np.stack([w, w * w], axis=-1))(own(q) / own(q0))[:, None], TOP)
                n[2:] = n[2] + now.size, n[3] + int((~(np.abs(now - old) <= 2 * HALF * old + 2 * TINY)).sum())
                if c >= 8:
                    n[:2] = n[0] + q.size, n[1] + int((~(np.abs(q - y2[1 - o, i172, c - 8]) <= EXACT * q)).sum())
    line(f"B {len(ids)} tiles, every chip: window sums of `base`, those of E17 and E17.2", *n[2:])
    line(f"B {len(ids)} tiles, every chip: mean squares of `base` and of renewals that a condition leaves as they are", *n[:2])
    # C
    su, layer = np.array([stage[b] for b in ids]), [bu[b][0] for b in ids]
    Wu, tw, chk = draws(list(su), B, e["seed_base"], 11, 1), np.array([J["tiles"][x] / layer.count(x) for x in layer]), np.array([J["checks"][s] for s in stages], float)
    q, T_, keep = ((1 - e["level"]) / 2, (1 + e["level"]) / 2), [float(t) for t in T], {}
    values = {k: [np.unique(v[:, j], return_inverse=True) for j in (0, 1)] for k, v in L.items()}                  # the limits of all replicates, sorted
    ends = lambda v: [v[0], *np.quantile(v[1:], q)]  # noqa: E731

    def shares(ci, si, near):
        """Healthy windows reported, every limit raised by the share `near`: age x replicate of the limits x tile, and with the limits of the sample age x chip x tile."""
        out, one, (w, _) = np.empty((len(T), B + 1, len(ids))), np.empty((len(T), nc, len(ids))), SETTINGS[si]
        for m, z in enumerate(R):
            f = growth(w, z["ms"][ci, :, :, 0], z["first"][ci, :, 0], z["law"], z["law_own"][MODELS.index(kinds[CASES[ci][2]])] if CASES[ci][2] in kinds else None, cap[su[m]])[:, :, None]
            x = z["healthy"][ci, ..., int(w == "constant"), :].astype(float)
            (u0, i0), (u1, i1) = values[which_limits(ci, si, su[m])]
            u0, u1 = u0 * (1 + near), u1 * (1 + near)
            for i in range(len(T)):
                a, b = (x[i, ..., 0] / f[i]).ravel(), (x[i, ..., 1] / f[i] ** 2).ravel()
                one[i, :, m] = ((a > u0[i0[0]]) | (b > u1[i1[0]])).reshape(nc, -1).mean(axis=1)
                # a window is not reported if both sums are at most their limits: counted over the grid of the limits
                k = np.searchsorted(u0, a) * (len(u1) + 1) + np.searchsorted(u1, b)
                k = np.bincount(k, minlength=(len(u0) + 1) * (len(u1) + 1)).reshape(len(u0) + 1, -1).cumsum(axis=0).cumsum(axis=1)
                out[i, :, m] = (a.size - k[i0, i1]) / a.size
        return out, one

    def rate(ci, si, near=0.0):
        """Per age: part -> replicates; part -> lowest and highest chip and largest tile; share of every array."""
        if (ci, si, near) not in keep:
            res = []
            for h, one in zip(*shares(ci, si, near)):
                v, c = {s: (Wu * h)[:, su == s].sum(axis=1) / Wu[:, su == s].sum(axis=1) for s in stages}, {s: one[:, su == s].mean(axis=1) for s in stages}
                for y in (v, c):
                    y["network"] = sum(y[s] * x for s, x in zip(stages, chk / chk.sum()))
                res.append((v, {s: [y.min(), y.max(), h[0, (su == s) | (s == "network")].max()] for s, y in c.items()}, one.ravel()))
            keep[ci, si, near] = res
        return keep[ci, si, near]

    def rows(name, key, want):
        """Rows of a table that belong there with their keys; the others are counted."""
        x = table(run / f"{name}.csv")
        k = [key(r) for r in x]
        line(f"C {name}.csv: every row once", len(want), len(set(k) ^ set(want)) + len(k) - len(set(k)))
        return [(r, y) for r, y in zip(x, k) if y in want]

    def agree(what, old, get):
        """Table values against get(near) with the limits as they are, and where they differ against the limits raised and lowered."""
        n = [0, 0, 0]
        for o, g in zip(old, get):
            o = np.array(o, float)
            off = ~(np.abs(o - g(0.0)) <= EXACT)
            y = np.sort([g(LIMIT), g(-LIMIT)], axis=0) if off.any() else (o, o)
            ok = (o >= y[0] - EXACT) & (o <= y[1] + EXACT)
            n = [n[0] + o.size, n[1] + int((off & ~ok).sum()), n[2] + int((off & ok).sum())]
        line(what, n[0], n[1], f"[{n[2]} from a window at its limit]" if n[2] else "")
    num = lambda r, *c: [float(r[k]) for k in c]  # noqa: E731
    case, setting = {(r, x): i for i, (r, _, x) in enumerate(CASES)}, {tuple(x): i for i, x in enumerate(SETTINGS)}
    at = lambda r: (case.get((r["run"], r["condition"]), -1), setting.get((r["width"], r["limits"]), -1))  # noqa: E731
    every = [(ci, si) for ci in range(len(CASES)) for si in used(ci)]
    x = rows("limits", lambda r: (r["devices"], {str(v): k for k, v in SHARES.items()}.get(r["share_above_each"]), r["stage"], r["centre"], r["sum"]),
             {(m, x, s, o, j) for m in cal for x in SHARES for s in stages for o in CENTRES for j in SUMS})
    equal("C limits.csv with its intervals", [ends(L[m, y, s, CENTRES.index(o)][:, SUMS.index(j)]) for _, (m, y, s, o, j) in x], [num(r, "limit", "lo", "hi") for r, _ in x], EXACT)
    old = {(names17.index(r["rule"]), r["stage"]): num(r, *SUMS) for r in table(D["E17"] / "limits.csv") if r["arm"] == "timed" and r["limits"] == "stage"}
    equal("C limits `full` of the devices of E17: those of E17", [L["hermes1", "full", s, o][0] for s in stages for o in (0, 1)], [old[rule[o], s] for s in stages for o in (0, 1)], SINGLE)
    level = e["level_kept"]
    x = rows("rates", lambda r: (*at(r), float(r["t_rel"]), r["part"]), {(*k, t, s) for k in every for t in T_ for s in (*stages, "network")})
    agree("C rates.csv: shares with their intervals, lowest and highest chip, largest tile", [num(r, "windows_reported", "lo", "hi", "lowest_chip", "highest_chip", "largest_tile") for r, _ in x],
          [lambda near, k=k: (lambda y: [*ends(y[0][k[3]]), *y[1][k[3]]])(rate(k[0], k[1], near)[T_.index(k[2])]) for _, k in x])
    x = rows("arrays", lambda r: (*at(r), float(r["t_rel"])), {(*k, t) for k in every for t in T_})

    def spread(k, near):
        """Arrays; share of them without a report and with more than 1 %; the largest one; part of the reports from the tenth with the most, windows of every array alike."""
        y = np.sort(rate(k[0], k[1], near)[T_.index(k[2])][2])[::-1]
        return [y.size, (y == 0).mean(), (y > level).mean(), y[0], y[:round(y.size / 10)].sum() / (y.sum() or 1.0)]
    agree("C arrays.csv", [num(r, "arrays", "without_a_report", "above_one_percent", "largest", "reports_from_top_tenth") for r, _ in x], [lambda near, k=k: spread(k, near) for _, k in x])
    x = rows("kept", lambda r: (*at(r), r["part"]), {(*k, s) for k in every for s in (*stages, "network")})
    top = lambda ci, si, part, near=0.0: np.max([v[part] for v, *_ in rate(ci, si, near)], axis=0)  # noqa: E731

    def verdict(k):
        """What holds over every age and at each of them."""
        z = ["exceeded" if v[1] > level else "kept" if v[2] <= level else "open" for v in (ends(v[k[2]]) for v, *_ in rate(*k[:2]))]
        return ["exceeded" if "exceeded" in z else "kept" if set(z) == {"kept"} else "open", *z]
    agree("C kept.csv: largest rate over the ages with its interval, and its age", [num(r, "largest_rate", "lo", "hi", "at_t_rel") for r, _ in x],
          [lambda near, k=k: [*ends(top(*k, near)), T_[int(np.argmax([v[k[2]][0] for v, *_ in rate(*k[:2], near)]))]] for _, k in x])
    ages = {float(c[3:-3]): c for c in x[0][0] if c.startswith("at_") and c.endswith("_t0")} if x else {}      # the column at_<age>_t0 of every age
    line("C kept.csv: what holds over every age and at each of them", len(x) * (1 + len(T)), sum(sum(a != b for a, b in zip([r["every_age"], *(r.get(ages.get(t)) for t in T_)], verdict(k))) for r, k in x))
    F = np.stack([z["faulty"].astype(float).mean(axis=2) for z in R], axis=-1)                           # condition, age, setting, fault, tile
    F = np.concatenate([F, F[..., NINE, :].mean(axis=-2, keepdims=True)], axis=-2)
    names = [*FAULTS, "nine"]
    x = rows("detection", lambda r: (*at(r), float(r["t_rel"]), r["fault"]), {(*k, t, f) for k in every for t in T_ for f in names})
    equal("C detection.csv: shares with their intervals", [ends(Wu @ (tw * F[ci, T_.index(t), si, names.index(f)]) / (Wu @ tw)) for _, (ci, si, t, f) in x], [num(r, "tiles", "lo", "hi") for r, _ in x], 0, SINGLE)
    x = rows("primary", lambda r: r["id"], {f"P{i + 1}" for i in range(len(CLAIMS))})
    which = {f"P{i + 1}": (case[r, c], setting[w, y]) for i, (r, c, w, y) in enumerate(CLAIMS)}
    est = lambda k, near=0.0: np.round(top(*which[k], "network", near) - level, 12)  # noqa: E731
    said = lambda ci, si: f"{CASES[ci][2]} of {CASES[ci][0]}, width {SETTINGS[si][0]}, limits {SETTINGS[si][1]}"  # noqa: E731
    line("C primary.csv: every claim names its condition, width and limits", len(x), sum(not r["claim"].endswith(" " + said(*which[k])) for r, k in x))
    agree("C primary.csv: estimates with their intervals", [num(r, "estimate", "lo", "hi") for r, _ in x], [lambda near, k=k: ends(est(k, near)) for _, k in x])
    p_ = {k: max(2 / B, min(1.0, 2 * min((est(k)[1:] <= 0).mean(), (est(k)[1:] >= 0).mean()))) for k in which}
    holm, h = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        h = max(h, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = h
    equal("C primary.csv: p values, Holm", [[p_[k], holm[k]] for _, k in x], [num(r, "p_at_most", "p_holm") for r, _ in x], EXACT)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return int(bool(c17.BAD))


if __name__ == "__main__":
    sys.exit(main())
