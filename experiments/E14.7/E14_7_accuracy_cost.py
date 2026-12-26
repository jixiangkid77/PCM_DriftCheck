#!/usr/bin/env python3
"""E14.7: accuracy lost to one fault in the running network, and the share of it that the tolerance band reports.

Run from the project root:

    python experiments/E14.7/E14_7_accuracy_cost.py              (full run)
    python experiments/E14.7/E14_7_accuracy_cost.py --smoke      (pipeline check, a part of the tiles, few images)
    python experiments/E14.7/E14_7_accuracy_cost.py --resume results/E14.7/<runstamp>

Outputs per run: results/E14.7/<runstamp>/{config.json, accuracy.csv, cases.csv, faults.csv, stages.csv,
coverage.csv, rest.csv, primary.csv, partial/*.npz}, logs/E14.7/E14.7_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import ctypes  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E14_2_config import FAULTS as FAULTS_3, E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E17_3_config import E173Config  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E14_7_config import COLUMN, E172_RUN, E173_RUN, E177_NINE, E17_RUN, LIMITS, MAIN, ROW, RULES, SPANS, E147Config  # noqa: E402

EXP = "E14.7"
FAULTS = COLUMN + ROW
BLOCKS = tuple(f"layer{li}.{b}" for li in (1, 2, 3, 4) for b in (0, 1))
_D = _LIB = None


# ---------------------------------------------------------------------------
# the running network with one fault
# ---------------------------------------------------------------------------

def compiled():
    """The layer of E14_7_layer.c, compiled for this processor."""
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "layer.so"
        subprocess.run(["cc", "-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(so), str(_HERE.parent / "E14_7_layer.c"), "-lm"], check=True)
        return ctypes.CDLL(str(so))


def ptr(a):
    assert a.dtype == np.float32 and a.flags.c_contiguous
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class Chip(e17.Chip):
    """E17's chip at one age, with the layers of E14_7_layer.c. Images are stored as image, row, column, channel, and the outputs
    of a layer include its batch normalization."""

    def set(self, t, ti):
        """Rescaling from the renewal at half the age, then the read state in use, as in E17.2."""
        D, W, g = self.D, self.D.W, self.D.e14.g_min
        self.at(max(t / 2.0, 1.0), 1 + 2 * ti)
        gain = self.gains("probe")
        self.at(t, 2 + 2 * ti)
        self.G, self.q, self.scale, self.offset = {}, {}, {}, {}
        for li, (n, (gp, gn, nup, nun)) in enumerate(self.state.items()):                 # the devices of the pairs one by one, same draws as at()
            ep, en = np.random.default_rng(np.random.SeedSequence([*self.seq, 1, li, 2 + 2 * ti])).standard_normal((2,) + gp.shape)
            pair = self.dev.read(gp, self.dev.drifted(gp, nup, t), t, ep), -self.dev.read(gn, self.dev.drifted(gn, nun, t), t, en)
            assert np.array_equal((pair[0] + pair[1]).astype(np.float32), self.M[n])
            self.G[n] = [np.ascontiguousarray(v, np.float32) for v in (self.M[n], *pair)]
            self.q[n] = np.ascontiguousarray(np.broadcast_to(D.q[n], (D.q[n].shape[0], gp.shape[1])), np.float32)
            f, p = gain[n] * D.aq[n] * D.scale[n] / (1.0 - g), n.replace("conv", "bn").replace("shortcut", "shortcut.1")
            if n == "linear":
                self.scale[n], self.offset[n] = np.full(gp.shape[1], f, np.float32), W["linear.bias"].astype(np.float32)
            else:
                s = W[p + ".weight"].astype(float) / np.sqrt(W[p + ".running_var"].astype(float) + 1e-5)
                self.scale[n], self.offset[n] = (s * f).astype(np.float32), (W[p + ".bias"] - W[p + ".running_mean"] * s).astype(np.float32)

    def shape(self, name, x):
        n, h, w, c = x.shape
        _, f, stride, pad, rows, ncol = self.D.specs[name]
        return (n, h, w, c, f, stride, pad), (n, (h + 2 * pad - f) // stride + 1, (w + 2 * pad - f) // stride + 1), rows, ncol

    def layer(self, name, x, change=None):
        """Outputs of a layer; change: (layer, columns, change of its outputs)."""
        s, o, rows, ncol = self.shape(name, x)
        out = np.empty((*o, ncol), np.float32)
        _LIB.layer(ptr(x), *s, ctypes.c_float(self.D.aq[name]), int(name == "conv1"), ptr(self.G[name][0]), rows, ncol, ptr(self.q[name]),
                   ptr(self.scale[name]), ptr(self.offset[name]), ptr(out))
        if change is not None and change[0] == name:
            out[..., change[1]] += change[2]
        return out

    def sums(self, name, x, r0, M):
        """Sums over the rows r0 to r0 + 127 of a layer for the columns of M, before conversion."""
        s, o, _, _ = self.shape(name, x)
        out, M = np.empty((*o, M.shape[1]), np.float32), np.ascontiguousarray(M, np.float32)
        _LIB.tile(ptr(x), *s, ctypes.c_float(self.D.aq[name]), int(name == "conv1"), ptr(M), r0, len(M), M.shape[1], ptr(out))
        return out

    def changes(self, name, x, tile, fp, faults):
        """Per fault the columns that it reaches and the change of their outputs. tile: first row, first column, columns."""
        r0, c0, cb = tile
        r, m = slice(r0, r0 + 128), self.D.e14.m
        j = c0 + fp["g"] * m + fp["j1"]
        code = lambda y, c: np.clip(np.rint(y / self.q[name][r0 // 128, c]), -128, 127).astype(np.int32)  # noqa: E731
        G, one, all_ = self.G[name], slice(j, j + 1), slice(c0, c0 + cb)
        y = self.sums(name, x, r0, G[0][r, all_])
        for f in faults:
            c = all_ if f in ROW else one
            old = code(y[..., c.start - c0:c.stop - c0], c)
            if f in ROW:
                k = np.rint(255.0 * self.sums(name, x, r0, np.eye(128)[:, [fp["i1"]]])).astype(np.int64)
                new = {"word_line_open": 0 * k, "dac_7_1": k | 128, "dac_7_0": k & 127}[f]
                now = code(y + (new - k) / 255.0 * G[0][r0 + fp["i1"], c], c)
            elif f == "data_line_open":                                    # the devices of one polarity no longer count
                now = code(self.sums(name, x, r0, G[2 - fp["pol"]][r, c]), c)
            else:
                now = e141.stuck_code(old, *map(int, f.split("_")[1:]))
            yield f, c, ((now - old) * self.q[name][r0 // 128, c] * self.scale[name][c]).astype(np.float32)

    def block(self, p, x, given=None, keep=None, change=None):
        """One residual block. given: outputs of its layers that are known; keep: takes its input and outputs."""
        o = dict(given or {})
        if "conv2" not in o:
            if "conv1" not in o:
                o["conv1"] = self.layer(p + ".conv1", x, change)
            o["conv2"] = self.layer(p + ".conv2", np.maximum(o["conv1"], 0), change)
        if (p + ".shortcut") in self.D.specs and "shortcut" not in o:
            o["shortcut"] = self.layer(p + ".shortcut", x, change)
        if keep is not None:
            keep[p] = {"x": x, **o}
        return np.maximum(o["conv2"] + o.get("shortcut", x), 0)

    def rest(self, x, first=0, keep=None, change=None):
        """Scores of the classes from the input of the block number first on."""
        for p in BLOCKS[first:]:
            x = self.block(p, x, None, keep, change)
        return self.layer("linear", x.mean(axis=(1, 2), keepdims=True)).reshape(len(x), -1)

    def whole(self, x, keep=None, change=None):
        return self.rest(np.maximum(self.layer("conv1", x), 0), 0, keep, change)

    def from_layer(self, name, change, keep):
        """The same from a layer on whose outputs change, with the stored outputs of the pass without a fault."""
        p, part = name.rsplit(".", 1)
        out = keep[p][part].copy()
        out[..., change[0]] += change[1]
        given = {k: v for k, v in keep[p].items() if k in {"conv1": ("shortcut",), "conv2": ("shortcut",), "shortcut": ("conv2",)}[part]}
        return self.rest(self.block(p, keep[p]["x"], {**given, part: out}), BLOCKS.index(p) + 1)


def site(bi, c, blocks, e17c, e14):
    """Site of the faults of tile bi on chip c, that of E17.2."""
    return e142m.sites(bi, c, 128, blocks[bi][3] // e14.m, e14.m, dataclasses.replace(E151Config(), seed_base=e17c.seed_base),
                       dataclasses.replace(E142Config(), seed_base=e17c.seed_base))


def images(D, e, e17c):
    """Images in use of E17 and further ones, the next of E14's permutation."""
    n = len(D.T["y"])
    perm = np.random.default_rng(np.random.SeedSequence([D.e14.seed_base, 1])).permutation(n)
    a = e17c.first_image + e17c.n_store + e17c.n_use
    return {"use": D.images["use"][1], "further": perm[a:a + e.n_further]}


def batch_job(kind, c, k, cases, blocks, e, e17c):
    """Classes given to one batch of images without a fault and with every case (tile, fault) of the list, one at a time, and by how
    much the score of the right class is above the best of the others."""
    D = _D
    idx = images(D, e, e17c)[kind][k * e.batch:(k + 1) * e.batch]
    chip = Chip(D, MODELS[D.e14.model], (e17c.seed_base, 9, 1, c))
    chip.set(e.t, E172Config().t.index(e.t))
    x, keep = np.ascontiguousarray(D.x(idx).transpose(0, 2, 3, 1)), {}
    y, free = D.T["y"][idx].astype(np.int8), chip.whole(x, keep)
    out = np.zeros((len(cases), *free.shape), np.float32)
    layers = list(dict.fromkeys(blocks[b][0] for b, _ in cases))               # one case per batch once more as a whole pass, another layer in every batch
    n = 10 * c + k
    inside = [i for i, (b, _) in enumerate(cases) if blocks[b][0] == layers[n % len(layers)]]
    twice = inside[n % len(inside)]
    for bi in sorted({b for b, _ in cases}):
        name, r0, c0, cb = blocks[bi]
        p, part = name.rsplit(".", 1)
        row = {FAULTS[f]: i for i, (b, f) in enumerate(cases) if b == bi}
        inp = np.maximum(keep[p]["conv1"], 0) if part == "conv2" else keep[p]["x"]
        for f, at, d in chip.changes(name, inp, (r0, c0, cb), site(bi, c, blocks, e17c, D.e14), row):
            out[row[f]] = chip.from_layer(name, (at, d), keep)
            if row[f] == twice:
                same = np.array_equal(chip.whole(x, None, (name, at, d)), out[twice])

    def lead(z):
        right = np.arange(z.shape[-1]) == y[:, None]
        return (z[..., right].reshape(z.shape[:-1]) - np.where(right, -np.inf, z).max(axis=-1)).astype(np.float16)

    return {"cases": np.array(cases, np.int16), "ref": free.argmax(axis=-1).astype(np.int8), "pred": out.argmax(axis=-1).astype(np.int8), "ref_lead": lead(free), "pred_lead": lead(out), "label": y,
            "whole": np.array([twice, same], np.int32)}


def worker(arg):
    kind, c, k, cases, blocks, e, e17c, run_dir = arg
    out = run_dir / "partial" / f"{kind}_{c}_{k}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = batch_job(kind, c, k, cases, blocks, e, e17c)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def results(run_dir, kind, chips, n_batch, n_tiles):
    """Images that a fault costs (1: right without it, wrong with it; -1: the reverse), tile x chip x fault x image, the cases that
    were run, the classes without a fault and the labels."""
    P = {(d, k): np.load(run_dir / "partial" / f"{kind}_{c}_{k}.npz") for d, c in enumerate(chips) for k in range(n_batch) if (run_dir / "partial" / f"{kind}_{c}_{k}.npz").exists()}
    n = next(iter(P.values()))["label"].size if P else 1
    cost, ran, ref, y = np.zeros((n_tiles, len(chips), len(FAULTS), n_batch * n), np.int8), np.zeros((n_tiles, len(chips), len(FAULTS)), bool), np.full((len(chips), n_batch * n), -1, np.int8), np.zeros(n_batch * n, np.int8)
    for (d, k), p in P.items():
        s, (b, f) = slice(k * n, (k + 1) * n), p["cases"].T
        ref[d, s], y[s], ran[b, d, f] = p["ref"], p["label"], True
        cost[b, d, f, s] = (p["ref"] == p["label"]).astype(np.int8) - (p["pred"] == p["label"])
    return cost, ran, ref, y


# ---------------------------------------------------------------------------
# windows reported for the same faults
# ---------------------------------------------------------------------------

def reported(runs, e, e17c, e15, J):
    """Shares of the reports, (rule, limits, span) -> replicates x tiles x chips x faults of a column, and for the healthy groups
    replicates x tiles: windows with a report, or runs of ten windows with one report or more."""
    use, ti, tf = J["blocks"]["use"], E172Config().t.index(e.t), E173Config().t.index(e.t)
    T = e17.Tables(runs["E17"], dataclasses.replace(e17c, n_boot=e.n_boot), e15, {"dev": J["blocks"]["dev"], "use": use}, J["tiles"], J["checks"])
    T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    first, new = [[dict(np.load(runs[k] / "records" / f"tile_{b}.npz")) for b in range(len(use))] for k in ("E17.2", "E17.3")]
    fi, out, healthy = [FAULTS_3.index(f) for f in COLUMN], {}, {}
    alpha = dict(zip(SPANS, (e.alpha_window, e.alpha_run)))
    any_of = lambda x, n: x.reshape(len(x), -1, n, x.shape[-1]).max(axis=2)  # noqa: E731
    for rule, off, width in RULES:
        o = band.OFFSETS.index(off)
        L = T.limits([x[0] for x in ARMS].index(MAIN_ARM), e17.NAMES.index("none_shrunk" if off == "none" else "p1_shrunk"), "stage")
        inv = [np.ones(r["ms"].shape[2:]) if width == "t0" else e177.inverse(width, r["ms"][o, ti], r["ms"][o, 0], r["rho"][o, 1, ti]) for r in first]
        H = [band.scaled(r["healthy"][o, ti], v[:, None, :]) for r, v in zip(first, inv)]
        F = []
        for a, n, v in zip(first, new, inv):
            r = v[np.arange(len(a["group"])), a["group"]]
            F.append(n["faulty"][o, tf][:, :, fi] * np.stack([r, r * r], axis=-1)[:, None, None].astype(np.float32))
        for span in SPANS:
            fac = np.empty((e.n_boot + 1, len(use)))
            for s in T.stages:                                                # factor per stage on both limits at equal shares of healthy windows or runs
                ids = np.nonzero(T.su == s)[0]
                v = [any_of(T.level(H[b], L[0, b]), span).ravel() for b in ids]
                fac[:, ids] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), T.Wu, 1.0 - alpha[span])[:, None]
            for lim in LIMITS:
                D, h = np.zeros((e.n_boot + 1, len(use), len(first[0]["group"]), len(COLUMN)), np.float32), np.zeros((e.n_boot + 1, len(use)))
                for b in range(len(use)):
                    key = L[:, b, :2].astype(np.float32) if lim == "t0" else fac[:, [b]]
                    u, back = np.unique(key, axis=0, return_inverse=True)
                    level = [None if lim == "t0" else any_of(T.level(x, L[0, b]), span) for x in (F[b], H[b])]
                    for i, q in enumerate(u):
                        hit = [any_of((x[..., 0] > q[0]) | (x[..., 1] > q[1]), span) if v is None else v > q[0] for x, v in zip((F[b], H[b]), level)]
                        D[back.ravel() == i, b], h[back.ravel() == i, b] = hit[0].mean(axis=1), hit[1].mean()
                out[rule, lim, span], healthy[rule, lim, span] = D, h
    return T, out, healthy


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def mean(x, w):
    """Mean over the cases of x with the weights w (replicates x cases each, or one row)."""
    return (x * w).sum(axis=1) / w.sum(axis=1)


def tables(run_dir, runs, e, e17c, e15, e14, J, chips, n_batch, log):
    use, nc, n_t = J["blocks"]["use"], len(COLUMN), len(J["blocks"]["use"])
    cost, ran, ref, y = results(run_dir, "use", chips, n_batch, n_t)
    more, ran2, ref2, y2 = results(run_dir, "further", chips, e.n_further // e.batch, n_t)
    T, D, healthy = reported(runs, e, e17c, e15, J)
    Wi = np.random.default_rng(np.random.SeedSequence([e.seed_base, 12])).multinomial(len(y), np.full(len(y), 1.0 / len(y)), e.n_boot)
    Wi = np.r_[np.ones((1, len(y))), Wi].astype(np.float32) * 100.0 / len(y)
    loss = np.stack([(Wi @ cost[:, d].reshape(-1, len(y)).T.astype(np.float32)).reshape(-1, n_t, len(FAULTS)) for d in range(len(chips))], axis=2)     # points: replicate, tile, chip, fault
    again = 100.0 * more.mean(axis=-1)
    over = lambda x: ran2 & (more.sum(axis=-1) > round(x * more.shape[-1]))  # noqa: E731
    harm = over(e.harm)
    keep = {}                                                                  # per group of faults: index of the cases, their tile and chip, and the two sets of weights
    for g, fs in (("column", range(nc)), ("row", range(nc, len(FAULTS)))):
        for f in fs:
            b, d = np.nonzero(ran[:, :, f])
            keep[f] = b, d, {"cases": T.Wu[:, b].astype(float), "network": T.Wu[:, b] * T.tile_w[b]}
        keep[g] = [np.concatenate([keep[f][i] for f in fs]) for i in (0, 1)] + [np.concatenate([np.full(len(keep[f][0]), f) for f in fs]),
                                                                              {k: np.concatenate([keep[f][2][k] for f in fs], axis=1) for k in ("cases", "network")}]
    val = lambda v: dict(zip(("value", "lo", "hi"), e17.interval(v, e.level)))  # noqa: E731
    rows = {k: [] for k in ("accuracy", "cases", "faults", "stages", "coverage", "rest", "primary")}
    old = [np.load(runs["E17.2"] / "partial" / f"chip_{c}.npz") if (runs["E17.2"] / "partial" / f"chip_{c}.npz").exists() else None for c in chips]
    for d, c in enumerate(chips):
        p = None if old[d] is None else old[d][f"pred_{E172Config().t.index(e.t)}"][:len(y)]
        rows["accuracy"].append({"chip": c, "accuracy_use": float((ref[d] == y).mean()), "accuracy_further": float((ref2[d] == y2).mean()) if (ref2[d] >= 0).all() else "",
                                 "other_class_than_E17.2": "" if p is None else int((p != ref[d]).sum()), "accuracy_E17.2": "" if p is None else float((p == y).mean())})
    for f, name in enumerate(FAULTS):
        for b, d in zip(*keep[f][:2]):
            fp = site(b, chips[d], use, e17c, e14)
            r = {"tile": b, "layer": use[b][0], "chip": chips[d], "fault": name, "row": use[b][1] + fp["i1"] if name in ROW else "", "column": "" if name in ROW else use[b][2] + fp["g"] * e14.m + fp["j1"],
                 "polarity": fp["pol"] if name == "data_line_open" else "", "lost_in_use": int(cost[b, d, f].sum()), "class_changed_right_to_wrong": int((cost[b, d, f] > 0).sum()),
                 "lost_further": int(more[b, d, f].sum()) if ran2[b, d, f] else "", "harmful": int(harm[b, d, f])}
            for rule, _, _ in RULES:
                for span in SPANS:
                    r[f"{rule}_{span * e15.window}"] = float(D[rule, "t0", span][0, b, d, f]) if f < nc else ""
            rows["cases"].append(r)
        b, d, w = keep[f]
        for scale in w:
            row = {"fault": name, "scale": scale, "cases": len(b), "harmful": int(harm[b, d, f].sum()), "largest_loss": float(again[b, d, f][ran2[b, d, f]].max(initial=0.0))}
            for k, v in (("loss", mean(loss[:, b, d, f], w[scale])), ("harmful_share", mean(harm[b, d, f][None] * 1.0, w[scale]))) + tuple(
                    (f"law_{span * e15.window}", mean(D["law", "t0", span][:, b, d, f], w[scale])) for span in SPANS if f < nc):
                row.update({k + {"value": "", "lo": "_lo", "hi": "_hi"}[q]: x for q, x in val(v).items()})
            rows["faults"].append({**{f"law_{span * e15.window}{q}": "" for span in SPANS for q in ("", "_lo", "_hi")}, **row})
    V, (b, d, f, w) = {}, keep["column"]
    h, l0 = harm[b, d, f], loss[:, b, d, f]
    for s in list(T.stages) + ["all"]:
        for g in ("column", "row"):
            b_, d_, f_, w_ = keep[g]
            i = np.nonzero((T.su[b_] == s) | (s == "all"))[0]
            for scale in w_:
                rows["stages"].append({"faults": g, "stage": s, "scale": scale, "cases": len(i), "harmful": int(harm[b_, d_, f_][i].sum()),
                                       **{"loss" + {"value": "", "lo": "_lo", "hi": "_hi"}[q]: x for q, x in val(mean(loss[:, b_, d_, f_][:, i], w_[scale][:, i])).items()},
                                       **{"harmful_share" + {"value": "", "lo": "_lo", "hi": "_hi"}[q]: x for q, x in val(mean(harm[b_, d_, f_][i][None] * 1.0, w_[scale][:, i])).items()}})
    def same_classes(x, w, h):
        """Mean over the cases that are not harmful, every class with the weight that it has among the harmful ones."""
        a = [(w[:, i] * h[i]).sum(axis=1) for i in (f == j for j in range(nc))]
        return sum(k * mean(x[:, i], w[:, i] * ~h[i]) for k, i in zip(a, (f == j for j in range(nc))) if k.any()) / sum(a)

    for (rule, lim, span), x in D.items():
        x = x[:, b, d, f]
        for scale in w:
            tw = T.Wu * (T.tile_w if scale == "network" else np.array([(b == i).sum() for i in range(n_t)]) > 0)
            for weight, v in (("healthy", mean(healthy[rule, lim, span], tw)), ("loss", mean(x, w[scale] * np.maximum(l0, 0.0))), ("harmful", mean(x, w[scale] * h)), ("other", mean(x, w[scale] * ~h)),
                              ("other_same_classes", same_classes(x, w[scale], h)), ("equal", mean(x, w[scale]))) + tuple((f"harmful_{100 * z:g}", mean(x, w[scale] * over(z)[b, d, f])) for z in e.harm_other):
                V[rule, lim, span, scale, weight] = v
                rows["coverage"].append({"rule": rule, "limits": lim, "inferences": span * e15.window, "scale": scale, "weight": weight, **val(v), "undefined": int(np.isnan(v).sum())})
            if span == SPANS[-1]:
                lost, left, hidden = mean(l0, w[scale]), mean(l0 * (1.0 - x), w[scale]), x[0] < 0.5
                rows["rest"].append({"rule": rule, "limits": lim, "scale": scale, **{k + {"value": "", "lo": "_lo", "hi": "_hi"}[q]: z for k, v in (("loss", lost), ("loss_not_reported", left), (
                    "loss_of_hidden", mean(l0[:, hidden], w[scale][:, hidden]))) for q, z in val(v).items()}, "hidden": int(hidden.sum()), "harmful_hidden": int((h & hidden).sum()),
                    "largest_hidden": float(again[b, d, f][hidden & ran2[b, d, f]].max(initial=0.0))})
    A = lambda rule, lim, span, weight: V[rule, lim, span, "cases", weight]  # noqa: E731
    claims = [("harmful faults, windows of 100 at 1 % of the healthy windows, law minus constant", A(MAIN, "matched", 1, "harmful") - A("constant", "matched", 1, "harmful")),
              ("the same, median minus law", A("median", "matched", 1, "harmful") - A(MAIN, "matched", 1, "harmful")),
              ("harmful faults, runs of 1000 at 5 % of the healthy runs, law minus constant", A(MAIN, "matched", 10, "harmful") - A("constant", "matched", 10, "harmful")),
              ("law, limits of t0, windows of 100, harmful faults minus the others", A(MAIN, "t0", 1, "harmful") - A(MAIN, "t0", 1, "other"))]
    if any(np.isnan(v).any() for _, v in claims):
        log.info("primary claims: a replicate holds no harmful case")
    p = [e17.p_value(v) for _, v in claims]
    for i, ((what, v), x, z) in enumerate(zip(claims, p, net14.holm(p))):
        est, lo, hi = e17.interval(v, e.level)
        rows["primary"].append({"id": f"P{i + 1}", "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": x, "p_holm": z})
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows, {k: T.by_stage(v) @ T.stage_w for k, v in healthy.items()}, {r: V[r, "matched", 1, "network", "equal"][0] for r, _, _ in RULES}


def table(path, **only):
    with open(path, encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if all(r[k] == v for k, v in only.items())]


def main() -> int:
    global _D, _LIB
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E14.7")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = E147Config()
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261319, batch=20, n_further=40, first_look=0.02, n_boot=100)
    runs = {k: ROOT / v for k, v in (("E17", E17_RUN), ("E17.2", E172_RUN), ("E17.3", E173_RUN))}
    e17c, e15, e14 = plan17(runs["E17"])
    own = ("E14.7/E14_7_accuracy_cost.py", "E14.7/E14_7_config.py", "E14.7/E14_7_layer.c", "E14.7/E14_7_protocol.md", "E14.7/independent/e147_check.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py",
           "E17.3/E17_3_config.py", "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [runs["E17"] / "limits.csv", runs["E17.2"] / "nine.csv", runs["E17.3"] / "nine.csv", ROOT / E177_NINE])
    missing = [k for k, v in h0.items() if v is None]
    if missing and not args.smoke:
        print("E14.7: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    chips, n_batch = [e.first_chip + d for d in range(e.chips)], (40 if args.smoke else e17c.n_use) // e.batch
    plan = json.loads(json.dumps({"e14_7": dataclasses.asdict(e), "runs": {k: v.name for k, v in runs.items()}, "column": COLUMN, "row": ROW, "rules": RULES, "limits": LIMITS, "spans": SPANS, "images_in_use": n_batch * e.batch,
                                  "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(COLUMN)} faults of a column on {e.chips} chips, {len(ROW)} of a row on {e.row_chips}, {n_batch * e.batch} images")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use = [tuple(b) for b in J["blocks"]["use"]]
    tiles = [b for b in range(len(use)) if not args.smoke or b % 6 == 0]
    _D, _LIB = e17.Design(e17c, e14, e15), compiled()
    log.info("network ready (%.0f s)", time.perf_counter() - t0)
    cases = {c: [(b, f) for b in tiles for f in range(len(FAULTS) if d < e.row_chips else len(COLUMN))] for d, c in enumerate(chips)}
    pooled([("use", c, k, cases[c], use, e, e17c, run_dir) for k in range(n_batch) for c in chips], e, log, t0, worker)
    cost, _, _, _ = results(run_dir, "use", chips, n_batch, len(use))
    look = cost.sum(axis=-1) >= np.ceil(e.first_look * cost.shape[-1] - 1e-9)
    second = {c: [(int(b), int(f)) for b, f in np.argwhere(look[:, d])] for d, c in enumerate(chips)}
    log.info("cases with a loss of %g or more of the images in use: %d of %d", e.first_look, sum(map(len, second.values())), sum(map(len, cases.values())))
    pooled([("further", c, k, second[c], use, e, e17c, run_dir) for k in range(e.n_further // e.batch) for c in chips if second[c]], e, log, t0, worker)
    rows, healthy, equal = tables(run_dir, runs, e, e17c, e15, e14, J, chips, n_batch, log)
    log.info("R0: images whose class without a fault differs from E17.2: %s of %d per chip", ", ".join(str(r["other_class_than_E17.2"]) for r in rows["accuracy"]), n_batch * e.batch)
    if not args.smoke:
        at = {"t_rel": str(e.t), "limits": "matched"}
        ref = {"constant": table(runs["E17.2"] / "nine.csv", rule="zero_t0", **at)[0]["nine_tiles"], "law": table(runs["E17.3"] / "nine.csv", rule="probe_law", fault_present="after", **at)[0]["nine_tiles"],
               "median": table(ROOT / E177_NINE, width="median", fault_present="after", t_rel=str(e.t))[0]["matched_tiles"]}
        log.info("R0: nine faults at 1 %% of the healthy windows against the tables of E17.2, E17.3 and E17.7: %s", ", ".join(f"{k} {equal[k]:.6f} and {float(v):.6f}" for k, v in ref.items()))
    done = sorted((run_dir / "partial").glob("*.npz"))
    seen = [(use[z["cases"][z["whole"][0], 0]][0], int(z["whole"][1])) for z in map(np.load, done)]
    log.info("R1: whole pass with one fault equal to the pass resumed at its layer: %d of %d batches, %d of %d layers", sum(x for _, x in seen), len(seen), len({n for n, _ in seen}), len({u[0] for u in use}))
    again, first = batch_job("use", chips[0], 0, cases[chips[0]], use, e, e17c), np.load(run_dir / "partial" / f"use_{chips[0]}_0.npz")
    log.info("R2: first batch computed again, every record equal: %s", all(np.array_equal(v, first[k]) for k, v in again.items()))
    for (rule, lim, span), v in healthy.items():
        log.info("%s, limits %s, %d inferences: healthy groups reported over the network %.4f (%.4f to %.4f)", rule, lim, span * e15.window, *e17.interval(v, e.level))
    for r in rows["stages"]:
        if r["scale"] == "cases":
            log.info("faults of a %s, %s: %d cases, mean loss %.3f points (%.3f to %.3f), harmful %d", r["faults"], r["stage"], r["cases"], r["loss"], r["loss_lo"], r["loss_hi"], r["harmful"])
    for r in rows["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
