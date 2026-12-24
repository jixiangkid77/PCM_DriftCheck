#!/usr/bin/env python3
"""E14 check R3: an independent check of one E14 run.

Written from experiments/E14/E14_protocol.md and the plan (experiments/E14/E14_config.py and the run's
config.json). The run code of E14 is neither imported nor copied. From the repository it uses the
device model (pcm_drift.devices.MODELS), E9's plan (E9Config), E11's plan and law tables
(E11Config, build_laws; E11's laws are an input of E14, not under test) and E14's plan. Everything
else is written here: the network (channel-last, an explicit loop over kernel positions, float32),
the DAC scales, the block list, the positions and block inputs, the programming of a block, drift
and read, the residuals, the thresholds of every rule, the fault residuals, the counts, the
deciles, the bootstrap, BCa and Holm, the effective weights and the predictions.

Command line (from the repository root):

    python experiments/E14/independent/e14_check.py --run results/E14/<runstamp> [--blocks N] [--log PATH]

Checks:
  1  plan and files: config.json against the plan and the protocol; the hashes of the input files
     (a smoke run: noted) and of the training scripts; the files written;
  2  R0 from the log: the reference logits (recomputed here for both networks), E11's base factors
     (the laws are rebuilt here), the block builder, the float accuracy (a full run), R2;
  3  the DAC full scale of every mapped layer, the layer table, the weight scales, the block list;
  4  blocks: for a subset (every block of a smoke run, --blocks N spread over the layers and the
     blocks of R2 otherwise) the inputs, the programmed block, the residuals at every t for both
     read treatments, thresholds of every rule, false-alarm counts, decile counts, fault detection
     counts, theta0 and rho_w, against records/detection.npz; every block: the records against
     blocks.csv and their internal consistency;
  5  tables from the records: fpr.csv, deciles.csv, detection.csv (ratio-of-sums bootstrap over
     blocks, BCa and percentile intervals);
  6  accuracy: the effective weights of every layer of the seed 0 draw at the last age for every
     variant, the predictions of the first accuracy images against records/<network>__0.npz;
     accuracy.csv, acc_contrasts.csv and primary.csv from the records (BCa over images, Holm);
  7  the lines of the log against the tables (R4).

Readings of the protocol where it leaves a choice (a mismatch can be traced to one of them):
  - the layer index of the block seed is the position among the detection layers (the convolutions
    with at least 128 rows, in forward order); the tiles of a layer are listed row-major (row tile
    outer) and four are drawn with Generator.choice without replacement, then sorted; a layer with
    fewer tiles gives all of them;
  - positions: Generator.choice(images x output rows x output columns, n, replace=False), decoded
    as (image, row, column) in row-major order; the inputs are the layer input of the float network
    (before the DAC) turned into codes round(clip(v / a, 0, 1) 255); the full scale a of a layer is
    recomputed here and compared with layers.csv (relative 1e-6), the codes and the accuracy runs
    then use the full scales of layers.csv, so that a difference of the last bits of the quantile
    does not move every rounding boundary;
  - the forward pass here and in the run sum in another order in float32, so a layer input can
    differ in its last bits and a code can land on the other side of a rounding boundary. If a
    rebuilt block differs from its records, the sets of at most two entries within 1e-4 + 4e-7 x code
    (in codes) of a boundary are searched whose change to the other code reproduces the records'
    rho_w (calibration inputs) and input statistics (evaluation inputs); the block is rebuilt with
    them and counts as agreeing only if every count and value then equals the records. The entries
    changed are listed in the report. Predictions are compared on the first accuracy images and may
    differ where the top-2 logit margin is below 1e-3 or below three times the distance between
    this float32 pass and the same pass in float64 (at least the median of that distance over the
    images; an 8-bit DAC at every layer turns a rounding difference into a change of the logits);
  - the streams of a block are the three children of SeedSequence([seed, 4, block]) (devices, reads,
    inferences); the devices are drawn as E9's builder draws them after the weights (four normal
    arrays of the block's shape with the checksum columns, then the reference cell); per time point
    the reads draw the positive and negative devices together and then the reference cell, the
    inferences draw the calibration normals and then the evaluation normals;
  - theta0 is numpy.quantile (linear) of |z| at t0 pooled over inferences and groups, the counts are
    the numbers of |z| strictly above the threshold; the input-normalized rules compare |z| with the
    threshold times n(x), their calibration divides by n(x) (1 where n(x) is 0); the deciles of n(x)
    are cut at the linear quantiles of the evaluation inferences, a value on a cut belongs to the
    upper decile;
  - faults: group and sites are drawn in the order group, row, position in the group (one device),
    then eight distinct cells of the group (rows x 16); a stuck device takes the farther of g_min
    and 1 from its target; the per-time residual of a fault replaces the read conductance, the
    per-inference residual the noise-free conductance, and its variance removes that of the device
    or column; the same standard normal of the group serves the faulty and the fault-free residual;
  - accuracy: the read draws of a layer are the positive and the negative array together; the layer
    index of the seeds is the position among all mapped layers; the sites of a layer are drawn tile
    by tile (rows outer), per tile: row, column, group, eight cells, open column; the drift
    compensation of a variant is the ratio of its own summed current at the first age to that at
    the age; the weight scale is the largest magnitude of the layer matrix;
  - N90 = the smallest n with 1 - (1 - p1)^n >= 0.9 per block (1 at p1 = 1), its median over the blocks;
  - intervals: B = n_boot replicates of integers(0, units, (B, units)) from the seeds of the
    protocol; BCa with the bias from the share of replicates below the estimate (half of the ties)
    and the acceleration from the leave-one-out values; the two-sided p value is twice the smaller
    tail level at which the BCa endpoint reaches 0 (at least 1/B).
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import NormalDist  # noqa: E402

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]

from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.provenance import present_names, same_version  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
from E14_config import (ACC_FAULTS, DET_FAULTS, INPUT_SHA256, MAIN, NETWORKS, READS, RULES,  # noqa: E402
                        SCRIPT_SHA256, E14Config)

DATA = REPO / "data" / "E14"
E11_RUN = REPO / "results" / "E11" / "20261220_1107"
READOUTS = ("direct", "ratio")
PROTOCOL_BLOCKS = 72
SMOKE_FIELDS = {"n_cal_img", "n_eval_img", "n_acc_img", "n_cal", "n_eval", "blocks_per_layer", "acc_seeds",
                "acc_t", "n_boot", "r2_blocks"}

TOL_CODE = 1e-9       # values recomputed from records and from the blocks (relative)
TOL_BCA = 1e-9        # rates, differences and interval endpoints (absolute)
TOL_DAC = 1e-6        # DAC full scales (relative)
TOL_R0A = 1e-4        # reference logits
TOL_R0B = 1e-6        # E11's base factors
MARGIN = 1e-3         # a prediction may differ only below this top-2 logit margin
N_ACC_CHECK = 100     # accuracy images whose predictions are recomputed


# ----------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------
def absdev(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
    d = np.where(a == b, 0.0, d)
    d = np.where(np.isnan(a) & np.isnan(b), 0.0, d)
    return np.where(np.isnan(d), np.inf, d)


def reldev(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
    r = np.where(a == b, 0.0, r)
    r = np.where(np.isnan(a) & np.isnan(b), 0.0, r)
    return np.where(np.isnan(r), np.inf, r)


class Report:
    """One line per named item: how many values were compared, how many differ, the worst case."""

    def __init__(self):
        self.items = {}

    def _item(self, name, kind, tol=None):
        if name not in self.items:
            self.items[name] = dict(kind=kind, tol=tol, n=0, bad=0, dev=0.0, where="", info="")
        return self.items[name]

    def _put(self, it, d, mine, ref, where, tol):
        d = np.asarray(d, dtype=float).ravel()
        it["n"] += d.size
        if d.size == 0:
            return
        nb = int(np.count_nonzero(d > tol))
        it["bad"] += nb
        k = int(np.argmax(d))
        if d[k] > it["dev"] or (nb and not it["where"]):
            it["dev"] = float(d[k])
            it["where"] = f"{where} #{k}".strip()
            it["info"] = f"{np.ravel(mine)[k]:.12g} vs {np.ravel(ref)[k]:.12g}"

    def _shape(self, it, a, b, where):
        if np.shape(a) != np.shape(b):
            it["n"] += 1
            it["bad"] += 1
            it["dev"] = math.inf
            it["where"] = f"{where} shape {np.shape(a)} vs {np.shape(b)}"
            return False
        return True

    def rel(self, name, mine, ref, tol, where=""):
        it = self._item(name, "rel", tol)
        if self._shape(it, mine, ref, where):
            mine, ref = np.atleast_1d(mine), np.atleast_1d(ref)
            self._put(it, reldev(mine, ref), mine, ref, where, tol)

    def absolute(self, name, mine, ref, tol, where=""):
        it = self._item(name, "abs", tol)
        if self._shape(it, mine, ref, where):
            mine, ref = np.atleast_1d(mine), np.atleast_1d(ref)
            self._put(it, absdev(mine, ref), mine, ref, where, tol)

    def exact(self, name, mine, ref, where=""):
        it = self._item(name, "exact")
        if self._shape(it, mine, ref, where):
            mine, ref = np.atleast_1d(np.asarray(mine)), np.atleast_1d(np.asarray(ref))
            neq = (mine != ref).ravel()
            it["n"] += neq.size
            nb = int(neq.sum())
            it["bad"] += nb
            if nb:
                k = int(np.argmax(neq))
                if not it["where"]:
                    it["where"] = f"{where} #{k}".strip()
                    it["info"] = f"{mine.ravel()[k]} vs {ref.ravel()[k]}"

    def flag(self, name, ok, where=""):
        it = self._item(name, "flag")
        it["n"] += 1
        if not ok:
            it["bad"] += 1
            if not it["where"]:
                it["where"] = str(where)

    def count(self, name, n_bad, n, where=""):
        it = self._item(name, "flag")
        it["n"] += n
        it["bad"] += n_bad
        if n_bad and not it["where"]:
            it["where"] = str(where)

    def note(self, name, text):
        self._item(name, "note")["info"] = text

    def lines(self):
        out, ok_all = [], True
        width = max([len(k) for k in self.items] + [40])
        for name, it in self.items.items():
            if it["kind"] == "note":
                out.append(f"{name:<{width}}  {it['info']}")
                continue
            ok = it["bad"] == 0 and it["n"] > 0
            ok_all &= ok
            if it["kind"] in ("rel", "abs"):
                val = f"{it['n'] - it['bad']} agree, {it['bad']} of {it['n']} differ, worst {it['dev']:.1e} " \
                      f"(tol {it['tol']:.0e})"
            else:
                val = f"{it['n'] - it['bad']} agree, {it['bad']} of {it['n']} differ"
            tail = ""
            if not ok:
                tail = "  [nothing compared]" if it["n"] == 0 else \
                    f"  [worst at {it['where']}" + (f": {it['info']}" if it["info"] else "") + "]"
            out.append(f"{name:<{width}}  {val:<64} {'ok' if ok else 'DIFFER'}{tail}")
        return out, ok_all


# ----------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------
def relpath(p):
    return os.path.relpath(Path(p).resolve(), REPO)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
        return list(rd.fieldnames or []), rows


def jnorm(x):
    return json.loads(json.dumps(x))


def num(s):
    if s is None or s == "":
        return math.nan
    return float(s)


# ----------------------------------------------------------------------------------------
# the network, channel-last, float32
# ----------------------------------------------------------------------------------------
def layer_specs(W):
    """Mapped layers in forward order: name -> dict(key, k, stride, pad, rows, cols)."""
    order = [("conv1", "conv1.weight", 1)]
    for li, st in enumerate((1, 2, 2, 2), start=1):
        for b in (0, 1):
            p = f"layer{li}.{b}"
            s = st if b == 0 else 1
            order.append((p + ".conv1", p + ".conv1.weight", s))
            order.append((p + ".conv2", p + ".conv2.weight", 1))
            if p + ".shortcut.0.weight" in W:
                order.append((p + ".shortcut", p + ".shortcut.0.weight", s))
    order.append(("linear", "linear.weight", 1))
    specs = {}
    for name, key, s in order:
        w = W[key]
        if w.ndim == 4:
            k = w.shape[2]
            specs[name] = dict(key=key, k=k, stride=s, pad=(k - 1) // 2, rows=w.shape[1] * k * k, cols=w.shape[0])
        else:
            specs[name] = dict(key=key, k=1, stride=1, pad=0, rows=w.shape[1], cols=w.shape[0])
    return specs


def weight_matrix(w):
    """Rows (input channel, ky, kx), columns output channels."""
    return np.ascontiguousarray(w.reshape(w.shape[0], -1).T, dtype=np.float32)


def kernel_form(M, spec):
    """(k, k, cin, cols) for a convolution, the matrix itself for the linear layer."""
    if spec["key"] == "linear.weight":
        return M
    k = spec["k"]
    return np.ascontiguousarray(M.reshape(M.shape[0] // (k * k), k, k, M.shape[1]).transpose(1, 2, 0, 3))


def conv_loop(x, K, stride, pad):
    """Convolution of a channel-last batch as a sum over kernel positions."""
    k = K.shape[0]
    n, h, w, c = x.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad else x
    ho, wo = (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1
    acc = None
    for ky in range(k):
        for kx in range(k):
            patch = xp[:, ky:ky + stride * (ho - 1) + 1:stride, kx:kx + stride * (wo - 1) + 1:stride, :]
            term = patch.reshape(-1, c) @ K[ky, kx]
            acc = term if acc is None else acc + term
    return acc.reshape(n, ho, wo, K.shape[3])


def dac_quantize(x, a, signed):
    if signed:
        lv = 127
        return (np.round(np.clip(x / a, -1.0, 1.0) * lv) / lv * a).astype(x.dtype)
    lv = 255
    return (np.round(np.clip(x / a, 0.0, 1.0) * lv) / lv * a).astype(x.dtype)


class Network:
    """Weights, reference and layer table of one network."""

    def __init__(self, name):
        wfile, rfile, _ = NETWORKS[name]
        self.name = name
        self.W = {k: v for k, v in np.load(DATA / wfile).items()}
        self.R = dict(np.load(DATA / rfile))
        self.specs = layer_specs(self.W)
        self.M0 = {n: weight_matrix(self.W[s["key"]]) for n, s in self.specs.items()}
        self._bn = {}

    def prepare(self, mats, dtype=np.float32):
        return {n: kernel_form(mats[n], self.specs[n]).astype(dtype) for n in self.specs}

    def bn(self, x, p):
        key = (p, x.dtype.str)
        if key not in self._bn:
            W = {k: self.W[p + k].astype(x.dtype) for k in (".weight", ".running_var", ".bias", ".running_mean")}
            sc = W[".weight"] / np.sqrt(W[".running_var"] + x.dtype.type(1e-5))
            self._bn[key] = (sc, W[".bias"] - W[".running_mean"] * sc)
        sc, sh = self._bn[key]
        return x * sc + sh

    def forward(self, x, kern, dac=None, probe=None):
        """Logits of a channel-last batch. kern: prepared matrices; dac: layer -> full scale."""
        def layer(name, inp):
            if probe is not None:
                probe(name, inp)
            if dac is not None:
                inp = dac_quantize(inp, dac[name], name == "conv1")
            if name == "linear":
                return inp @ kern[name] + self.W["linear.bias"].astype(inp.dtype)
            sp = self.specs[name]
            return conv_loop(inp, kern[name], sp["stride"], sp["pad"])

        x = np.maximum(self.bn(layer("conv1", x), "bn1"), 0)
        for li in (1, 2, 3, 4):
            for b in (0, 1):
                p = f"layer{li}.{b}"
                o = np.maximum(self.bn(layer(p + ".conv1", x), p + ".bn1"), 0)
                o = self.bn(layer(p + ".conv2", o), p + ".bn2")
                sc = self.bn(layer(p + ".shortcut", x), p + ".shortcut.1") if p + ".shortcut" in self.specs else x
                x = np.maximum(o + sc, 0)
        return layer("linear", x.mean(axis=(1, 2)))

    def images(self, T, idx, dtype=np.float32):
        x = T["x"][idx].astype(np.float32) / np.float32(255.0)
        return ((x - self.R["mean"][None, None, None, :]) / self.R["std"][None, None, None, :]).astype(dtype)

    def logits(self, T, idx, kern, dac=None, batch=100):
        dt = next(iter(kern.values())).dtype
        out = [self.forward(self.images(T, idx[i:i + batch], dt), kern, dac) for i in range(0, len(idx), batch)]
        return np.concatenate(out)


def margin_of(lg):
    s = np.sort(lg, axis=1)
    return s[:, -1] - s[:, -2]


# ----------------------------------------------------------------------------------------
# splits, DAC scales, blocks, inputs
# ----------------------------------------------------------------------------------------
def make_splits(P, n_test):
    perm = np.random.default_rng(np.random.SeedSequence([P.seed_base, 1])).permutation(n_test)
    a, b = P.n_cal_img, P.n_cal_img + P.n_eval_img
    return perm[:a], perm[a:b], perm[b:b + P.n_acc_img]


def detection_layers(specs, P):
    return [n for n, s in specs.items() if n not in ("conv1", "linear") and s["rows"] >= P.tile]


def block_list(specs, P):
    out = []
    for li, n in enumerate(detection_layers(specs, P)):
        rows, cols = specs[n]["rows"], specs[n]["cols"]
        cb = min(P.tile, cols)
        tiles = [(r, c) for r in range(rows // P.tile) for c in range(cols // cb)]
        rng = np.random.default_rng(np.random.SeedSequence([P.seed_base, 2, li]))
        pick = sorted(rng.choice(len(tiles), size=min(P.blocks_per_layer, len(tiles)), replace=False))
        for t in pick:
            out.append((n, tiles[t][0] * P.tile, tiles[t][1] * cb, cb))
    return out


def output_shapes(net, T, idx0):
    shapes = {}

    def probe(name, inp):
        if inp.ndim == 4:
            sp = net.specs[name]
            shapes[name] = ((inp.shape[1] + 2 * sp["pad"] - sp["k"]) // sp["stride"] + 1,
                            (inp.shape[2] + 2 * sp["pad"] - sp["k"]) // sp["stride"] + 1)

    net.forward(net.images(T, idx0[:1]), net.prepare(net.M0), None, probe)
    return shapes


def draw_positions(blocks, shapes, n_img, n, P, part):
    out = []
    for bi, (layer, r0, c0, cb) in enumerate(blocks):
        ho, wo = shapes[layer]
        rng = np.random.default_rng(np.random.SeedSequence([P.seed_base, 3, bi, part]))
        flat = rng.choice(n_img * ho * wo, size=n, replace=False)
        out.append(np.stack([flat // (ho * wo), (flat // wo) % ho, flat % wo], axis=1))
    return out


def image_pass(net, T, idx, P, want_scales, extract):
    """One float forward pass over the images idx. Returns (DAC scales or None, raw block inputs).
    extract: bi -> (layer, row0, positions); raw inputs are returned per bi (n, tile), float32."""
    kern = net.prepare(net.M0)
    q = Fraction(repr(P.act_quantile))
    per_image = {}
    tops = {n: [] for n in net.specs}
    k_top = {}
    raw = {bi: np.zeros((len(pos), P.tile), np.float32) for bi, (_, _, pos) in extract.items()}
    by_layer = {}
    for bi, (layer, r0, pos) in extract.items():
        by_layer.setdefault(layer, []).append(bi)
    state = {"i0": 0, "nb": 0}

    def probe(name, inp):
        if want_scales:
            if name not in per_image:
                per_image[name] = inp[0].size
                n_all = per_image[name] * len(idx)
                i_star = -(-(q.numerator * (n_all - 1)) // q.denominator)
                k_top[name] = n_all - i_star
            v = (np.abs(inp) if name == "conv1" else inp).ravel()
            k = k_top[name]
            if v.size > k:
                v = np.partition(v, v.size - k)[v.size - k:]
            tops[name].append(v)
        if name in by_layer:
            sp = net.specs[name]
            k, s, pad = sp["k"], sp["stride"], sp["pad"]
            xp = np.pad(inp, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad else inp
            for bi in by_layer[name]:
                _, r0, pos = extract[bi]
                sel = np.nonzero((pos[:, 0] >= state["i0"]) & (pos[:, 0] < state["i0"] + state["nb"]))[0]
                if sel.size == 0:
                    continue
                j = np.arange(r0, r0 + P.tile)
                ch, ky, kx = j // (k * k), (j // k) % k, j % k
                im = (pos[sel, 0] - state["i0"])[:, None]
                raw[bi][sel] = xp[im, (pos[sel, 1] * s)[:, None] + ky[None, :],
                                  (pos[sel, 2] * s)[:, None] + kx[None, :], ch[None, :]]

    for i0 in range(0, len(idx), P.batch):
        state["i0"], state["nb"] = i0, len(idx[i0:i0 + P.batch])
        net.forward(net.images(T, idx[i0:i0 + P.batch]), kern, None, probe)
    scales = None
    if want_scales:
        scales = {}
        for n in net.specs:
            v = np.concatenate(tops[n])
            scales[n] = float(np.partition(v, v.size - k_top[n])[v.size - k_top[n]])
    return scales, raw


def to_codes(raw, a, P):
    lv = 2 ** P.dac_bits - 1
    return np.round(np.clip(raw / a, 0.0, 1.0) * lv).astype(np.uint8)


# ----------------------------------------------------------------------------------------
# one block
# ----------------------------------------------------------------------------------------
def far_value(target, g_min):
    """The farther of g_min and 1 from the target."""
    return np.where(target - g_min < 1.0 - target, 1.0, g_min)


def fault_sites(bi, R, K, P):
    rng = np.random.default_rng(np.random.SeedSequence([P.seed_base, 7, bi]))
    g = int(rng.integers(K))
    i1 = int(rng.integers(R))
    j1 = int(rng.integers(P.m))
    cells = rng.choice(R * P.m, size=P.group8, replace=False)
    return g, i1, g * P.m + j1, cells // P.m, g * P.m + cells % P.m


def var_parts(tab_ve, v, w, U, lam, k, digital):
    """Row variance given the weights: Ve(U) / k (analog checksum) + lam^2 sum_j Ve(w_j)."""
    data = lam ** 2 * np.interp(w, v, tab_ve).sum(axis=-1)
    ck = 0.0 if digital else np.interp(U, v, tab_ve) / k
    return ck + data


def rebuild_block(bi, blk, Wn, codes_c, codes_e, dev, t_grid, laws, th_e11, P, g_ref):
    layer, r0, c0, cb = blk
    m, c, g_min = P.m, P.c, P.g_min
    lam = c / m
    Wb = Wn[r0:r0 + P.tile, c0:c0 + cb]
    R, C = Wb.shape
    K = C // m
    nT = len(t_grid)
    s_dev, s_read, s_inf = np.random.SeedSequence([P.seed_base, 4, bi]).spawn(3)
    r_dev, r_read, r_inf = (np.random.default_rng(s) for s in (s_dev, s_read, s_inf))
    # E9's array: checksum values, programmed devices and drift exponents, the reference cell
    U = np.clip(lam * Wb.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
    V = np.concatenate([Wb, U], axis=1)
    tg_p = g_min + (1.0 - g_min) * np.maximum(V, 0.0)
    tg_n = g_min + (1.0 - g_min) * np.maximum(-V, 0.0)
    xi_p, xi_n, ze_p, ze_n = r_dev.standard_normal((4, R, C + K))
    x_ref, z_ref = r_dev.standard_normal(2)
    gp, gn = dev.program(tg_p, xi_p), dev.program(tg_n, xi_n)
    nup, nun = dev.drift_nu(tg_p, ze_p), dev.drift_nu(tg_n, ze_n)
    gr = float(dev.program(np.array(g_ref), x_ref))
    nur = float(dev.drift_nu(np.array(g_ref), z_ref))
    lv = float(2 ** P.dac_bits - 1)
    Xc, Xe = codes_c.astype(np.float64) / lv, codes_e.astype(np.float64) / lv
    X2c, X2e = Xc ** 2, Xe ** 2
    nxc = np.sqrt(X2c.sum(axis=1, keepdims=True) / (R / 3.0))
    nxe = np.sqrt(X2e.sum(axis=1, keepdims=True) / (R / 3.0))
    g_f, i1, col1, rows8, cols8 = fault_sites(bi, R, K, P)

    def defect(L):
        return L[:, C:] - lam * L[:, :C].reshape(R, K, m).sum(axis=2)

    res = {(trt, part): [] for trt in READS for part in ("c", "e")}
    fres = {(f, trt): [] for f in DET_FAULTS for trt in READS}
    ratio = []
    g0 = None
    for ti, t in enumerate(t_grid):
        Gp, Gn = dev.drifted(gp, nup, t), dev.drifted(gn, nun, t)
        L_nf = Gp - Gn
        e_p, e_n = r_read.standard_normal((2, R, C + K))
        Gp_r, Gn_r = dev.read(gp, Gp, t, e_p), dev.read(gn, Gn, t, e_n)
        L_rd = Gp_r - Gn_r
        D_rd, D_nf = defect(L_rd), defect(L_nf)
        F = float(dev.read_factor(t))
        v_p = (np.abs(Gp) * dev.q_read(gp) * F) ** 2
        v_n = (np.abs(Gn) * dev.q_read(gn) * F) ** 2
        v_c = v_p + v_n
        Vn = v_c[:, C:] + lam ** 2 * v_c[:, :C].reshape(R, K, m).sum(axis=2)
        Gr = dev.drifted(np.array(gr), np.array(nur), t)
        rd_ref = float(dev.read(np.array(gr), Gr, t, r_read.standard_normal()))
        if ti == 0:
            g0 = rd_ref
        ratio.append(g0 / rd_ref)
        z_c = r_inf.standard_normal((Xc.shape[0], K))
        z_e = r_inf.standard_normal((Xe.shape[0], K))
        res[("per_time", "c")].append(Xc @ D_rd)
        res[("per_time", "e")].append(Xe @ D_rd)
        res[("per_inference", "c")].append(Xc @ D_nf + np.sqrt(X2c @ Vn) * z_c)
        res[("per_inference", "e")].append(Xe @ D_nf + np.sqrt(X2e @ Vn) * z_e)
        # change of the row defects of the faulty group: read state, noise-free, read variance
        zero = np.zeros(R)
        ch = {}
        a, b, v = zero.copy(), zero.copy(), zero.copy()
        s1 = float(far_value(tg_p[i1, col1], g_min))
        a[i1], b[i1], v[i1] = -lam * (s1 - Gp_r[i1, col1]), -lam * (s1 - Gp[i1, col1]), -lam ** 2 * v_p[i1, col1]
        ch["data_device_stuck"] = (a, b, v)
        a, b, v = zero.copy(), zero.copy(), zero.copy()
        s8 = far_value(tg_p[rows8, cols8], g_min)
        np.add.at(a, rows8, -lam * (s8 - Gp_r[rows8, cols8]))
        np.add.at(b, rows8, -lam * (s8 - Gp[rows8, cols8]))
        np.add.at(v, rows8, -lam ** 2 * v_p[rows8, cols8])
        ch["data_group8_stuck"] = (a, b, v)
        ch["data_column_open"] = (lam * L_rd[:, col1], lam * L_nf[:, col1], -lam ** 2 * v_c[:, col1])
        a, b, v = zero.copy(), zero.copy(), zero.copy()
        sk = float(far_value(tg_p[i1, C + g_f], g_min))
        a[i1], b[i1], v[i1] = sk - Gp_r[i1, C + g_f], sk - Gp[i1, C + g_f], -v_p[i1, C + g_f]
        ch["checksum_device_stuck"] = (a, b, v)
        ch["checksum_column_open"] = (-L_rd[:, C + g_f], -L_nf[:, C + g_f], -v_c[:, C + g_f])
        for f in DET_FAULTS:
            a, b, v = ch[f]
            fres[(f, "per_time")].append(Xe @ (D_rd[:, g_f] + a))
            fres[(f, "per_inference")].append(
                Xe @ (D_nf[:, g_f] + b) + np.sqrt(np.maximum(X2e @ (Vn[:, g_f] + v), 0.0)) * z_e[:, g_f])
    ratio = np.array(ratio)

    rho_w, rho_wr = block_rho(Wb, Xc, laws, P)

    q = 1.0 - P.fpr0
    nR = len(RULES)
    fpr = np.zeros((nR, 2, nT), np.int64)
    dec = np.zeros((nR, 2, nT, P.n_deciles), np.int64)
    det = np.zeros((len(DET_FAULTS), nR, 2, nT), np.int64)
    theta = []
    cuts = np.quantile(nxe[:, 0], np.linspace(0.0, 1.0, P.n_deciles + 1)[1:-1])
    dbin = np.searchsorted(cuts, nxe[:, 0], side="right")
    for ki, trt in enumerate(READS):
        for ro in READOUTS:
            sc = ratio if ro == "ratio" else np.ones(nT)
            zc = [sc[ti] * res[(trt, "c")][ti] for ti in range(nT)]
            ze = [sc[ti] * res[(trt, "e")][ti] for ti in range(nT)]
            th_b = float(np.quantile(np.abs(zc[0]), q))
            th_i = float(np.quantile(np.abs(zc[0]) / np.where(nxc > 0, nxc, 1.0), q))
            th_e = float(np.quantile(np.abs(zc[-1]), q))
            theta.append((th_b, th_i, th_e))
            for ri, (name, ro_, kind) in enumerate(RULES):
                if ro_ != ro:
                    continue
                for ti in range(nT):
                    if kind == "band":
                        thr = th_b * laws["base"][(f"band_{ro}", trt)][ti]
                    elif kind == "bandw":
                        thr = th_b * (rho_w[ti] if ro == "direct" else rho_wr[ti])
                    elif kind == "innormcal":
                        thr = th_i * laws["base"][(f"innorm_{ro}", trt)][ti] * nxe
                    elif kind == "innorm":
                        thr = th_e11[("innorm", trt)] * laws["base"][(f"innorm_{ro}", trt)][ti] * nxe
                    elif kind == "bandsyn":
                        thr = th_e11[("plain", trt)] * laws["base"][(f"band_{ro}", trt)][ti]
                    elif kind == "const_t0":
                        thr = th_b
                    elif kind == "const_eol":
                        thr = th_e
                    else:
                        thr = float(np.quantile(np.abs(zc[ti]), q))
                    hit = np.abs(ze[ti]) > thr
                    fpr[ri, ki, ti] = int(hit.sum())
                    dec[ri, ki, ti] = np.bincount(dbin, weights=hit.sum(axis=1), minlength=P.n_deciles)
                    thr_inf = thr[:, 0] if np.ndim(thr) else thr
                    for fi, f in enumerate(DET_FAULTS):
                        det[fi, ri, ki, ti] = int((np.abs(sc[ti] * fres[(f, trt)][ti]) > thr_inf).sum())
    return {"fpr": fpr, "dec": dec, "det": det, "K": K, "n_eval": Xe.shape[0], "theta": np.array(theta),
            "dec_n": np.bincount(dbin, minlength=P.n_deciles) * K, "nx_mean": float(nxe.mean()),
            "nx_cv": float(nxe.std() / nxe.mean()), "rho_w": rho_w, "rho_wr": rho_wr,
            "x_zero": float((Xe == 0).mean())}


def block_rho(Wb, Xc, laws, P):
    """Spread of the row defects of the block at every t, relative to t0, from E11's per-value tables, the
    block's weights and its calibration inputs (direct readout, and with the ratio-to-direct factor)."""
    R, C = Wb.shape
    m, lam = P.m, P.c / P.m
    K = C // m
    w3 = Wb.reshape(R, K, m)
    U2 = np.clip(lam * w3.sum(axis=2), -1.0, 1.0)
    X2c = Xc * Xc
    s2 = []
    for ti in range(len(laws["h"])):
        h = laws["h"][ti]
        mu = np.interp(U2, laws["v"], h) - lam * np.interp(w3, laws["v"], h).sum(axis=2)
        var = var_parts(laws["ve"][ti], laws["v"], w3, U2, lam, 1, False)
        s2.append(((Xc @ mu) ** 2).mean() + (X2c @ var).mean())
    rho_w = np.sqrt(np.array(s2) / s2[0])
    kr = np.asarray(laws["sig_r"], float) / np.asarray(laws["sig_d"], float)
    return rho_w, rho_w * kr / kr[0]


def input_stats(codes, P, R):
    """Mean and coefficient of variation of n(x) = sqrt(sum x^2 / (R / 3)) and the share of zero codes."""
    X = codes.astype(np.float64) / float(2 ** P.dac_bits - 1)
    nx = np.sqrt((X * X).sum(axis=1) / (R / 3.0))
    return np.array([nx.mean(), nx.std() / nx.mean(), float((codes == 0).mean())])


# ----------------------------------------------------------------------------------------
# agreement of a rebuilt block with its records
# ----------------------------------------------------------------------------------------
REC_KEYS = ("fpr", "dec", "det", "dec_n", "K", "n_eval", "theta", "rho_w", "rho_wr", "nx_mean", "nx_cv", "x_zero")
AMB_ABS, AMB_REL = 1e-4, 4e-7       # a code within AMB_ABS + AMB_REL x code of a rounding boundary is ambiguous
AMB_MAX, AMB_SIZE = 40, 2           # most ambiguous entries searched (nearest to a boundary), largest set changed


def record_of(Z, net, bi):
    return {k: Z[f"{net}__{bi}__{k}"] for k in REC_KEYS}


def rec_stats(rec):
    return np.array([float(rec["nx_mean"]), float(rec["nx_cv"]), float(rec["x_zero"])])


def agrees(mine, rec):
    """Whether a rebuilt block equals its records: counts exactly, the other values to TOL_CODE."""
    if not all(np.array_equal(mine[k], rec[k]) for k in ("fpr", "dec", "det", "dec_n")):
        return False
    pairs = [(mine["theta"], rec["theta"]), (mine["rho_w"], rec["rho_w"]), (mine["rho_wr"], rec["rho_wr"]),
             (np.array([mine["nx_mean"], mine["nx_cv"], mine["x_zero"]]), rec_stats(rec))]
    return all(float(reldev(a, b).max()) <= TOL_CODE for a, b in pairs)


def boundary_codes(raw, a, codes, P):
    """Entries whose DAC code could fall on the other side of its rounding boundary when the layer input is
    computed with another summation order in float32: (row, column, the code not taken), nearest to a boundary first."""
    top = 2 ** P.dac_bits - 1
    x = raw.astype(np.float64) / a * top
    frac = x - np.floor(x)
    near = (np.abs(frac - 0.5) < AMB_ABS + AMB_REL * np.abs(x)) & (x > 0) & (x < top - 0.5)
    ii, jj = np.nonzero(near)
    order = np.argsort(np.abs(frac[ii, jj] - 0.5) / (AMB_ABS + AMB_REL * np.abs(x[ii, jj])), kind="stable")
    ii, jj = ii[order], jj[order]
    low = np.floor(x[ii, jj]).astype(np.int64)
    other = np.where(codes[ii, jj] == low, low + 1, low)
    return list(zip(ii.tolist(), jj.tolist(), other.tolist()))


def flip_sets(amb, codes, ok):
    """Smallest sets (up to AMB_SIZE entries) of the ambiguous entries whose change to the other code makes
    ok(codes) true; the empty set if the codes already do."""
    if ok(codes):
        return [[]]
    amb = amb[:AMB_MAX]
    for size in range(1, AMB_SIZE + 1):
        found = []
        for sub in itertools.combinations(range(len(amb)), size):
            trial = codes.copy()
            for k in sub:
                trial[amb[k][0], amb[k][1]] = amb[k][2]
            if ok(trial):
                found.append([amb[k] for k in sub])
        if found:
            return found
    return []


def reconcile(rebuild, codes_c, codes_e, raw_c, raw_e, a, rec, mine, Wb, laws, P):
    """The forward pass here and the one of the run sum in another order, so a layer input can differ in its
    last bits and a code land on the other side of a DAC rounding boundary. If the rebuilt block differs from
    its records, the sets of ambiguous entries are searched whose change to the other code reproduces the
    records' rho_w (calibration inputs) and input statistics (evaluation inputs); the block is rebuilt with
    them and kept if it then equals the records. Returns the rebuild, the codes and the entries changed
    (the original rebuild if the records are not reached)."""
    if agrees(mine, rec):
        return mine, codes_c, codes_e, []
    R = Wb.shape[0]
    rho_target = np.concatenate([rec["rho_w"], rec["rho_wr"]])

    def ok_c(codes):
        r1, r2 = block_rho(Wb, codes.astype(np.float64) / float(2 ** P.dac_bits - 1), laws, P)
        return float(reldev(np.concatenate([r1, r2]), rho_target).max()) <= TOL_CODE

    def ok_e(codes):
        return float(reldev(input_stats(codes, P, R), rec_stats(rec)).max()) <= TOL_CODE

    sets_c = flip_sets(boundary_codes(raw_c, a, codes_c, P), codes_c, ok_c)
    sets_e = flip_sets(boundary_codes(raw_e, a, codes_e, P), codes_e, ok_e)
    for sc in sets_c[:3]:
        for se in sets_e[:3]:
            cc, ce = codes_c.copy(), codes_e.copy()
            for i, j, o in sc:
                cc[i, j] = o
            for i, j, o in se:
                ce[i, j] = o
            res = rebuild(cc, ce)
            if agrees(res, rec):
                return res, cc, ce, [("calibration", i, j) for i, j, _ in sc] + [("evaluation", i, j) for i, j, _ in se]
    return mine, codes_c, codes_e, []


# ----------------------------------------------------------------------------------------
# intervals
# ----------------------------------------------------------------------------------------
ND = NormalDist()


def bca_parts(boot, est, jk):
    B = len(boot)
    frac = (np.sum(boot < est) + 0.5 * np.sum(boot == est)) / B
    z0 = ND.inv_cdf(min(max(frac, 0.5 / B), 1.0 - 0.5 / B))
    d = jk.mean() - jk
    den = float((d ** 2).sum())
    acc = float((d ** 3).sum()) / (6.0 * den ** 1.5) if den > 0 else 0.0
    return z0, acc


def bca(boot, est, jk, level=0.95):
    z0, acc = bca_parts(boot, est, jk)
    out = []
    for za in (ND.inv_cdf((1.0 - level) / 2.0), ND.inv_cdf((1.0 + level) / 2.0)):
        adj = ND.cdf(z0 + (z0 + za) / (1.0 - acc * (z0 + za)))
        out.append(float(np.percentile(boot, 100.0 * adj)))
    return out[0], out[1]


def bca_p(boot, est, jk):
    """Two-sided p of a difference: the level at which the BCa endpoint reaches 0."""
    B = len(boot)
    z0, acc = bca_parts(boot, est, jk)
    p0 = (np.sum(boot < 0.0) + 0.5 * np.sum(boot == 0.0)) / B
    w = ND.inv_cdf(min(max(p0, 0.5 / B), 1.0 - 0.5 / B)) - z0
    if 1.0 + acc * w <= 0.0:
        return 1.0 / B
    lev = ND.cdf(w / (1.0 + acc * w) - z0)
    return float(min(max(2.0 * min(lev, 1.0 - lev), 1.0 / B), 1.0))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        out[i] = run
    return out


def ratio_stats(num_, den_, idx, level=0.95):
    est = num_.sum() / den_.sum()
    boot = num_[idx].sum(axis=1) / den_[idx].sum(axis=1)
    jk = (num_.sum() - num_) / (den_.sum() - den_)
    lo, hi = bca(boot, est, jk, level)
    plo, phi = np.percentile(boot, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return est, lo, hi, float(plo), float(phi), boot, jk


# ----------------------------------------------------------------------------------------
# tables from the records
# ----------------------------------------------------------------------------------------
NUMERIC_KEYS = {"t_rel", "seed", "block"}


def norm_key(field, v):
    if field in NUMERIC_KEYS and v != "":
        return float(v)
    return str(v)


def compare_table(rep, fname, header, mine, rows_file, keys, abs_cols=(), rel_cols=(), exact_cols=(),
                  str_cols=(), other=(), tol=TOL_BCA, tol_rel=TOL_CODE):
    """Compare the rows of a CSV file with recomputed rows (list of dicts), column by column."""
    cols = list(keys) + list(abs_cols) + list(rel_cols) + list(exact_cols) + list(str_cols)
    missing = [c for c in cols if c not in header]
    rep.flag(f"{fname}: columns", not missing, f"missing {missing}")
    if missing:
        return
    extra = [c for c in header if c not in cols and c not in other]
    if extra:
        rep.note(f"(note) {fname}: further columns", ", ".join(extra))
    fm = {}
    for r in rows_file:
        fm[tuple(norm_key(k, r[k]) for k in keys)] = r
    mm = {tuple(norm_key(k, r[k]) for k in keys): r for r in mine}
    same = set(fm) == set(mm) and len(rows_file) == len(mine) == len(fm)
    rep.flag(f"{fname}: row set ({len(mine)} rows)", same, f"{len(fm)} rows in file")
    common = [k for k in mm if k in fm]
    for c in abs_cols:
        rep.absolute(f"{fname}: {c}", np.array([float(mm[k][c]) for k in common]),
                     np.array([num(fm[k][c]) for k in common]), tol)
    for c in rel_cols:
        rep.rel(f"{fname}: {c}", np.array([float(mm[k][c]) for k in common]),
                np.array([num(fm[k][c]) for k in common]), tol_rel)
    for c in exact_cols:
        rep.exact(f"{fname}: {c}", np.array([float(mm[k][c]) for k in common]),
                  np.array([num(fm[k][c]) for k in common]))
    for c in str_cols:
        rep.exact(f"{fname}: {c}", np.array([str(mm[k][c]) for k in common]),
                  np.array([fm[k][c] for k in common]))


def detection_tables(rep, run, P, t_grid, blocks, Z, nets, files):
    """fpr.csv, deciles.csv and detection.csv from the records. Returns the cells needed for P1 to P4."""
    nb = len(blocks)
    idx = np.random.default_rng(np.random.SeedSequence([P.seed_base, 11])).integers(0, nb, (P.n_boot, nb))
    rows_f, rows_d, rows_t, cells = [], [], [], {}
    for net in nets:
        def rec(bi, k):
            return Z[f"{net}__{bi}__{k}"]
        n_eval = np.array([float(rec(bi, "n_eval")) for bi in range(nb)])
        den = np.array([float(rec(bi, "n_eval")) * float(rec(bi, "K")) for bi in range(nb)])
        dn = np.stack([rec(bi, "dec_n") for bi in range(nb)]).astype(float)
        FP = np.stack([rec(bi, "fpr") for bi in range(nb)]).astype(float)
        DC = np.stack([rec(bi, "dec") for bi in range(nb)]).astype(float)
        DT = np.stack([rec(bi, "det") for bi in range(nb)]).astype(float)
        for ri, (name, ro, kind) in enumerate(RULES):
            for ki, trt in enumerate(READS):
                for ti, t in enumerate(t_grid):
                    num_ = FP[:, ri, ki, ti]
                    est, lo, hi, plo, phi, boot, jk = ratio_stats(num_, den, idx)
                    cells[(net, name, trt, ti)] = (est, boot, jk)
                    per = num_ / den
                    rows_f.append(dict(network=net, rule=name, readout=ro, kind=kind, read=trt, t_rel=t, fpr=est,
                                       fpr_lo=lo, fpr_hi=hi, fpr_pct_lo=plo, fpr_pct_hi=phi,
                                       block_p50=float(np.median(per)), block_p90=float(np.quantile(per, 0.9)),
                                       block_max=float(per.max()),
                                       blocks_above_budget=int((per > P.fpr_budget_ucb).sum())))
                    row = dict(network=net, rule=name, read=trt, t_rel=t)
                    for d in range(P.n_deciles):
                        row[f"d{d + 1}"] = float(DC[:, ri, ki, ti, d].sum() / dn[:, d].sum())
                    top = ratio_stats(DC[:, ri, ki, ti, -1], dn[:, -1], idx)
                    bot = ratio_stats(DC[:, ri, ki, ti, 0], dn[:, 0], idx)
                    row.update(top_lo=top[1], top_hi=top[2], bottom_lo=bot[1], bottom_hi=bot[2])
                    cells[(net, name, trt, ti, "dec")] = (top[0] - bot[0], top[5] - bot[5], top[6] - bot[6])
                    rows_d.append(row)
                    for fi, f in enumerate(DET_FAULTS):
                        p1 = DT[:, fi, ri, ki, ti] / n_eval
                        e, lo, hi = ratio_stats(DT[:, fi, ri, ki, ti], n_eval, idx)[:3]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            x90 = math.log(0.1) / np.log(1.0 - p1)
                        n90 = np.where(p1 >= 1.0, 1.0, np.where(p1 > 0.0, np.ceil(x90 - 1e-9), np.inf))
                        rows_t.append(dict(network=net, fault=f, rule=name, read=trt, t_rel=t, p1=e, p1_lo=lo,
                                           p1_hi=hi, block_p1_p50=float(np.median(p1)), n90_p50=float(np.median(n90)),
                                           blocks_p1_below_2fpr0=int((p1 <= 2 * P.fpr0).sum()), blocks=nb))
    h, r = files["fpr.csv"]
    compare_table(rep, "fpr.csv", h, rows_f, r, ("network", "rule", "read", "t_rel"),
                  abs_cols=("fpr", "fpr_lo", "fpr_hi", "fpr_pct_lo", "fpr_pct_hi", "block_p50", "block_p90",
                            "block_max"),
                  exact_cols=("blocks_above_budget",), str_cols=("readout", "kind"))
    h, r = files["deciles.csv"]
    compare_table(rep, "deciles.csv", h, rows_d, r, ("network", "rule", "read", "t_rel"),
                  abs_cols=tuple(f"d{d + 1}" for d in range(P.n_deciles)) + ("top_lo", "top_hi", "bottom_lo",
                                                                              "bottom_hi"))
    h, r = files["detection.csv"]
    compare_table(rep, "detection.csv", h, rows_t, r, ("network", "fault", "rule", "read", "t_rel"),
                  abs_cols=("p1", "p1_lo", "p1_hi", "block_p1_p50"), rel_cols=("n90_p50",),
                  exact_cols=("blocks_p1_below_2fpr0", "blocks"))
    return cells, rows_f


def consistency(rep, Z, nets, nb, P, t_grid, names):
    """Properties of the records of every block that follow from the definitions."""
    ri_of = {n: i for i, n in enumerate(names)}
    bad_sum = bad_range = bad_t0 = bad_ratio = 0
    n_ = 0
    for net in nets:
        for bi in range(nb):
            fpr, dec, det = Z[f"{net}__{bi}__fpr"], Z[f"{net}__{bi}__dec"], Z[f"{net}__{bi}__det"]
            K, ne = int(Z[f"{net}__{bi}__K"]), int(Z[f"{net}__{bi}__n_eval"])
            n_ += 1
            bad_sum += int(not np.array_equal(dec.sum(axis=-1), fpr))
            bad_range += int(fpr.max() > ne * K or fpr.min() < 0 or det.max() > ne or det.min() < 0
                             or int(Z[f"{net}__{bi}__dec_n"].sum()) != ne * K)
            # at t0 the band, bandw, constant and oracle thresholds are the block's theta0
            for ro in READOUTS:
                a = [fpr[ri_of[f"{k}_{ro}"], :, 0] for k in ("band", "bandw", "const_t0", "oracle")]
                bad_t0 += int(any(not np.array_equal(a[0], x) for x in a[1:]))
            bad_ratio += int(not np.array_equal(fpr[ri_of["const_t0_direct"], :, 0],
                                                fpr[ri_of["const_t0_ratio"], :, 0]))
    rep.count("records: decile counts sum to the false-alarm counts (every block)", bad_sum, n_)
    rep.count("records: counts within 0 ... inferences x groups, deciles sum to inferences x groups", bad_range, n_)
    rep.count("records: at t0 band, bandw, const_t0 and oracle give the same counts", bad_t0, 2 * n_)
    rep.count("records: at t0 the ratio readout equals the direct readout", bad_ratio, n_)


# ----------------------------------------------------------------------------------------
# accuracy
# ----------------------------------------------------------------------------------------
def tile_sites(rows, cols, seed, li, P):
    """Sites of the faults in every tile of a layer: one device, eight devices of a group, one column."""
    rng = np.random.default_rng(np.random.SeedSequence([P.seed_base, 10, seed, li]))
    T = P.tile
    one_i, one_j, g_i, g_j, col = [], [], [], [], []
    for ra in range(0, rows, T):
        rb = min(ra + T, rows)
        for ca in range(0, cols, T):
            cb = min(ca + T, cols)
            one_i.append(ra + int(rng.integers(rb - ra)))
            one_j.append(ca + int(rng.integers(cb - ca)))
            g = int(rng.integers(max(1, (cb - ca) // P.m)))
            ga, gb = ca + g * P.m, min(ca + (g + 1) * P.m, cb)
            nc = (rb - ra) * (gb - ga)
            cells = rng.choice(nc, size=min(P.group8, nc), replace=False)
            g_i += list(ra + cells // (gb - ga))
            g_j += list(ga + cells % (gb - ga))
            col.append((ra, rb, ca + int(rng.integers(cb - ca))))
    return (np.array(one_i), np.array(one_j)), (np.array(g_i), np.array(g_j)), col


def effective_weights(net, seed, age_last, P, dev, variants):
    """Effective matrices {variant: {layer: float32}} at the age index age_last, drift compensated
    against the first age."""
    g_min = P.g_min
    eff = {v: {} for v in variants}
    for li, (name, sp) in enumerate(net.specs.items()):
        Wm = net.M0[name].astype(np.float64)
        s_l = float(np.abs(Wm).max())
        V = np.clip(Wm / s_l, -1.0, 1.0)
        rows, cols = V.shape
        tg_p = g_min + (1.0 - g_min) * np.maximum(V, 0.0)
        tg_n = g_min + (1.0 - g_min) * np.maximum(-V, 0.0)
        xi_p, xi_n, ze_p, ze_n = np.random.default_rng(
            np.random.SeedSequence([P.seed_base, 9, seed, li])).standard_normal((4, rows, cols))
        gp, gn = dev.program(tg_p, xi_p), dev.program(tg_n, xi_n)
        nup, nun = dev.drift_nu(tg_p, ze_p), dev.drift_nu(tg_n, ze_n)
        del xi_p, xi_n, ze_p, ze_n
        one, grp, col = tile_sites(rows, cols, seed, li, P)
        tot0, now = {}, {}
        for ai in sorted({0, age_last}):
            t = P.acc_t[ai]
            e_p, e_n = np.random.default_rng(
                np.random.SeedSequence([P.seed_base, 12, seed, li, ai])).standard_normal((2, rows, cols))
            Gp = dev.read(gp, dev.drifted(gp, nup, t), t, e_p)
            Gn = dev.read(gn, dev.drifted(gn, nun, t), t, e_n)
            for v in variants:
                Gp_v, Gn_v = Gp, Gn
                if v != "noise":
                    Gp_v, Gn_v = Gp.copy(), Gn.copy()
                    if v == "data_device_stuck":
                        Gp_v[one] = far_value(tg_p[one], g_min)
                    elif v == "data_group8_stuck":
                        Gp_v[grp] = far_value(tg_p[grp], g_min)
                    else:
                        for ra, rb, j in col:
                            Gp_v[ra:rb, j] = 0.0
                            Gn_v[ra:rb, j] = 0.0
                tot = float((Gp_v + Gn_v).sum())
                if ai == 0:
                    tot0[v] = tot
                if ai == age_last:
                    now[v] = (tot, ((Gp_v - Gn_v) * (s_l / (1.0 - g_min))))
        for v in variants:
            eff[v][name] = (now[v][1] * (tot0[v] / now[v][0])).astype(np.float32)
    return eff


# ----------------------------------------------------------------------------------------
# log
# ----------------------------------------------------------------------------------------
def read_log(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            m = re.match(r"\[[^\]]*\]\s+\w+\s+(.*)$", ln.rstrip("\n"))
            out.append(m.group(1) if m else ln.rstrip("\n"))
    return out


# ----------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------
class Plan:
    """The run's plan as attributes."""

    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, tuple(v) if isinstance(v, list) else v)


def main():
    ap = argparse.ArgumentParser(description="independent check of an E14 run")
    ap.add_argument("--run", required=True)
    ap.add_argument("--blocks", type=int, default=6, help="blocks per network rebuilt (a smoke run: all)")
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    run = Path(args.run).resolve()
    rep = Report()
    out_lines = []

    def say(s=""):
        print(s, flush=True)
        out_lines.append(s)

    cfgj = json.loads((run / "config.json").read_text(encoding="utf-8"))
    plan = cfgj["plan"]
    smoke = bool(plan["smoke"])
    P = Plan(plan["e14"])
    default = E14Config()
    dev = MODELS[default.model]
    e9 = E9Config()
    nets = list(NETWORKS)
    say(f"# E14 independent check of {relpath(run)} ({'smoke run' if smoke else 'full run'})")

    # ---------------- 1 plan and files
    jp = jnorm(dataclasses.asdict(default))
    if smoke:
        rest = {k: v for k, v in jp.items() if k not in SMOKE_FIELDS}
        rep.flag("plan: fields outside the smoke reductions equal E14_config", {k: plan["e14"][k] for k in rest} == rest)
        rep.flag("plan: smoke sizes (blocks per layer 1, 300 inferences, 200 accuracy images, one seed, two ages)",
                 P.blocks_per_layer == 1 and P.n_cal == 300 and P.n_eval == 300 and P.n_acc_img == 200
                 and len(P.acc_seeds) == 1 and len(P.acc_t) == 2 and P.acc_t[0] == 1.0)
    else:
        rep.flag("plan: equals E14_config", plan["e14"] == jp)
    rep.flag("config.json: the plan's e14 section is the run's configuration", cfgj["config"] == plan["e14"])
    k_t = int(math.ceil(math.log10(e9.horizon_s / dev.t0_s) - 1e-12))
    full_grid = [10.0 ** i for i in range(k_t + 1)]
    rep.flag("plan: time points t/t0 = 10^0 ... 10^6 (E11's grid)" if not smoke else
             "plan: time points are 1, 1e2, 1e6 (a subset of E11's grid)",
             plan["t_grid"] == (full_grid if not smoke else [1.0, 1e2, 1e6]))
    t_grid = list(plan["t_grid"])
    exp_jobs = [["detection"]] + [["digital", n] for n in nets] + [[n, s] for n in nets for s in P.acc_seeds]
    rep.flag("plan: jobs (detection, digital references, seeds of both networks)",
             sorted(map(json.dumps, plan["jobs"])) == sorted(map(json.dumps, exp_jobs)))
    rep.flag("plan: rules, faults, networks and main network equal E14_config",
             plan["rules"] == jnorm(RULES) and plan["det_faults"] == list(DET_FAULTS)
             and plan["acc_faults"] == list(ACC_FAULTS) and plan["networks"] == jnorm(NETWORKS)
             and plan["main"] == MAIN and plan["data_sha256"] == INPUT_SHA256)
    # input files
    for n, s in INPUT_SHA256.items():
        have = sha256(DATA / n) if (DATA / n).exists() else None
        if smoke:
            rep.note(f"(note) data/E14/{n}", "equals the frozen hash" if have == s else
                     ("file absent" if have is None else "differs from the frozen hash (smoke run)"))
        else:
            rep.flag(f"data/E14/{n} equals the frozen SHA-256", have is not None and have == s and s != "", n)
    for n, s in SCRIPT_SHA256.items():
        rep.flag(f"experiments/E14/{n} equals the frozen SHA-256", sha256(REPO / "experiments" / "E14" / n) == s, n)
    bad, seen = [], 0
    for k, v in present_names(cfgj["input_sha256"]).items():
        if k in ("experiments/E14/E14_workload.py", "experiments/E14/independent/e14_check.py"):
            continue
        seen += 1
        if not same_version(REPO, k, v):
            bad.append(k)
    rep.count("config.json: hashed inputs (code, plans, E11 run files) equal the files or a version of them in the history", len(bad), seen,
              ", ".join(bad))
    need = ["config.json", "layers.csv", "blocks.csv", "fpr.csv", "deciles.csv", "detection.csv", "accuracy.csv",
            "acc_contrasts.csv", "primary.csv", "records/detection.npz", "partial/detection.json"]
    need += [f"records/digital__{n}.npz" for n in nets] + [f"records/{n}__{s}.npz" for n in nets for s in P.acc_seeds]
    miss = [f for f in need if not (run / f).exists()]
    rep.count("files: every table and record of the plan is present", len(miss), len(need), ", ".join(miss))
    if miss:
        rep.note("(note) missing files", ", ".join(miss))
        lines, _ = rep.lines()
        for ln in lines:
            say(ln)
        say("R3 independent check: FAIL")
        (run / "independent_check.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        return 1
    files = {n: read_csv(run / n) for n in ("layers.csv", "blocks.csv", "fpr.csv", "deciles.csv", "detection.csv",
                                            "accuracy.csv", "acc_contrasts.csv", "primary.csv")}
    meta = json.loads((run / "partial" / "detection.json").read_text(encoding="utf-8"))
    Z = np.load(run / "records" / "detection.npz")
    T = dict(np.load(DATA / "test_set.npz"))

    # ---------------- networks, splits, DAC scales, block list, inputs
    ctx = {n: Network(n) for n in nets}
    cal_idx, ev_idx, acc_idx = make_splits(P, len(T["y"]))
    blocks = block_list(ctx[MAIN].specs, P)
    nb = len(blocks)
    same_blocks = all(block_list(ctx[n].specs, P) == blocks for n in nets)
    rep.flag("block list: the same tiles for both networks", same_blocks)
    rep.flag("block list: the blocks of the run (partial/detection.json)",
             [list(b) for b in blocks] == meta["blocks"], f"{nb} blocks here, {len(meta['blocks'])} there")
    short = [n for n in detection_layers(ctx[MAIN].specs, P)
             if sum(1 for b in blocks if b[0] == n) < P.blocks_per_layer]
    rep.note("(note) blocks", f"{nb} blocks ({len(detection_layers(ctx[MAIN].specs, P))} layers, "
             f"{P.blocks_per_layer} per layer requested; fewer tiles than that in: {', '.join(short) or 'none'})"
             + ("" if smoke or nb == PROTOCOL_BLOCKS else f"; the protocol text states {PROTOCOL_BLOCKS}"))
    log_path = Path(args.log).resolve() if args.log else REPO / "logs" / "E14" / f"E14_{cfgj['runstamp']}.log"

    # subset of blocks
    n_sub = nb if smoke or args.blocks >= nb else args.blocks
    pick = set(np.unique(np.round(np.linspace(0, nb - 1, n_sub)).astype(int)).tolist())
    pick |= set(range(min(P.r2_blocks, nb)))
    subset = sorted(pick)

    aq, raw_c, raw_e, shapes = {}, {}, {}, {}
    for n in nets:
        net = ctx[n]
        shapes = output_shapes(net, T, cal_idx)
        pc = draw_positions(blocks, shapes, len(cal_idx), P.n_cal, P, 0)
        pe = draw_positions(blocks, shapes, len(ev_idx), P.n_eval, P, 1)
        aq[n], raw_c[n] = image_pass(net, T, cal_idx, P, True, {bi: (blocks[bi][0], blocks[bi][1], pc[bi])
                                                              for bi in subset})
        _, raw_e[n] = image_pass(net, T, ev_idx, P, False, {bi: (blocks[bi][0], blocks[bi][1], pe[bi])
                                                          for bi in subset})

    # R0a: reference logits, both networks
    r0a = {}
    for n in nets:
        net = ctx[n]
        lg = net.logits(T, np.arange(net.R["logits"].shape[0]), net.prepare(net.M0))
        r0a[n] = (float(np.abs(lg - net.R["logits"]).max() / np.abs(net.R["logits"]).max()),
                  int((lg.argmax(1) == net.R["logits"].argmax(1)).sum()), lg.shape[0])
        rep.flag(f"R0a {n}: reference logits recomputed (largest relative difference {r0a[n][0]:.1e}, "
                 f"argmax equal {r0a[n][1]} of {r0a[n][2]})", r0a[n][0] <= TOL_R0A and r0a[n][1] == r0a[n][2], n)

    # layers.csv
    rows_l, scale_of = [], {}
    for n in nets:
        for name, sp in ctx[n].specs.items():
            scale_of[(n, name)] = float(np.abs(ctx[n].M0[name].astype(np.float64)).max())
            rows_l.append(dict(network=n, layer=name, kernel=sp["k"], stride=sp["stride"], rows=sp["rows"],
                               cols=sp["cols"], dac_full_scale=aq[n][name]))
    h, r = files["layers.csv"]
    compare_table(rep, "layers.csv", h, rows_l, r, ("network", "layer"), rel_cols=("dac_full_scale",),
                  exact_cols=("kernel", "stride", "rows", "cols"), other=("weight_scale",), tol_rel=TOL_DAC)
    block_layers = {b[0] for b in blocks}
    ws_bad, ws_n, ws_blank = [], 0, 0
    for row in r:
        key = (row["network"], row["layer"])
        if key not in scale_of:
            continue
        if row["weight_scale"] == "":
            ws_blank += 1
            if row["layer"] in block_layers:
                ws_bad.append(key)
            continue
        ws_n += 1
        if reldev(float(row["weight_scale"]), scale_of[key]) > TOL_CODE:
            ws_bad.append(key)
    rep.count("layers.csv: weight_scale is the largest weight magnitude of the layer (layers with blocks: required)",
              len(ws_bad), ws_n + ws_blank, str(ws_bad[:2]))
    rep.note("(note) layers.csv: weight_scale", f"{ws_n} values compared, {ws_blank} blank (layers without blocks)")
    ms = sorted(meta["scales"])
    rep.rel("partial/detection.json: weight scales of the layers with blocks",
            np.array([scale_of[tuple(k.split("|"))] for k in ms]), np.array([meta["scales"][k] for k in ms]), TOL_CODE)
    rep.flag("partial/detection.json: DAC scales equal layers.csv",
             all(meta["aq"][n][k] == float(next(x for x in r if x["network"] == n and x["layer"] == k)[
                 "dac_full_scale"]) for n in nets for k in ctx[n].specs))
    for n in nets:
        D = np.load(run / "records" / f"digital__{n}.npz")
        rep.rel(f"records/digital__{n}.npz: DAC scales (layer order)", np.array([aq[n][k] for k in ctx[n].specs]),
                D["aq"], TOL_DAC)
    # from here on the codes and the accuracy runs use the full scales of the run (checked above to 1e-6)
    aq = {n: {r_["layer"]: float(r_["dac_full_scale"]) for r_ in files["layers.csv"][1] if r_["network"] == n}
          for n in nets}
    # blocks.csv: block list
    mine_b = []
    for n in nets:
        for bi, (layer, r0, c0, cb) in enumerate(blocks):
            mine_b.append(dict(network=n, block=bi, layer=layer, row0=r0, col0=c0, cols=cb, groups=cb // P.m))
    h, r = files["blocks.csv"]
    compare_table(rep, "blocks.csv", h, mine_b, r, ("network", "block"), str_cols=("layer",),
                  exact_cols=("row0", "col0", "cols", "groups"),
                  other=("nx_mean", "nx_cv", "input_zero_share") + tuple(
                      f"{a}_{t}_{ro}" for a in ("theta0", "theta_in") for t in READS for ro in READOUTS))
    # blocks.csv against the records (every block)
    cols_t = [("theta0", 0, "theta0_{}_{}"), ("theta_in", 1, "theta_in_{}_{}")]
    rec_rows = {}
    for row in r:
        rec_rows[(row["network"], int(row["block"]))] = row
    for n in nets:
        v_rec, v_csv, nx_rec, nx_csv = [], [], [], []
        for bi in range(nb):
            row = rec_rows.get((n, bi))
            if row is None:
                continue
            th = Z[f"{n}__{bi}__theta"]
            for _, c_i, pat in cols_t:
                for k, (trt, ro) in enumerate([(a, b) for a in READS for b in READOUTS]):
                    v_rec.append(th[k][c_i])
                    v_csv.append(float(row[pat.format(trt, ro)]))
            nx_rec += [float(Z[f"{n}__{bi}__nx_mean"]), float(Z[f"{n}__{bi}__nx_cv"]), float(Z[f"{n}__{bi}__x_zero"])]
            nx_csv += [float(row["nx_mean"]), float(row["nx_cv"]), float(row["input_zero_share"])]
        rep.rel(f"blocks.csv {n}: theta0 and theta_in of every block equal the records", np.array(v_csv),
                np.array(v_rec), 1e-12)
        rep.rel(f"blocks.csv {n}: nx_mean, nx_cv, input_zero_share of every block equal the records",
                np.array(nx_csv), np.array(nx_rec), 1e-12)

    # ---------------- laws and E11 inputs
    e11 = E11Config()
    e9l = e9
    if smoke:
        e9l = dataclasses.replace(e9, law_rows=40_000)
        e11 = dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
    laws = build_laws(0, E11_VARIANTS[0], e9l, e11, t_grid)
    th_e11 = {}
    _, cal_rows = read_csv(E11_RUN / "calibration.csv")
    for row in cal_rows:
        if row["variant"] == "hermes1" and row["class"] in ("plain", "innorm"):
            th_e11[(row["class"], row["read"])] = float(row["theta"])
    rep.rel("partial/detection.json: E11's theta0 (calibration.csv of run 20261220_1107)",
            np.array([th_e11[k] for k in sorted(th_e11)]),
            np.array([meta["theta_e11"][f"{k[0]}|{k[1]}"] for k in sorted(th_e11)]), 1e-12)
    r0b = 0.0
    _, fr_rows = read_csv(E11_RUN / "fpr.csv")
    for row in fr_rows:
        if row["variant"] == "hermes1" and row["rule"] in ("band_direct", "band_ratio", "innorm_direct", "innorm_ratio"):
            tl = float(row["t_rel"])
            if tl in t_grid:
                r0b = max(r0b, abs(laws["base"][(row["rule"], row["read"])][t_grid.index(tl)] - float(row["base_factor"])))
    rep.absolute("partial/detection.json: the laws rebuilt here (E11's base factors, direct and ratio)",
                 np.array([laws["base"][(k.split("|")[0], k.split("|")[1])] for k in sorted(meta["base"])]).ravel(),
                 np.array([meta["base"][k] for k in sorted(meta["base"])]).ravel(), TOL_BCA)
    rep.absolute("R0b: largest difference to E11's base factors, recomputed (the log's value)", np.array([r0b]),
                 np.array([meta["r0b"]]), TOL_BCA)
    if smoke:
        rep.note("(note) R0b", f"{r0b:.3g} with the reduced law sizes of a smoke run (full run: at most {TOL_R0B:g})")
    else:
        rep.flag(f"R0b: largest difference to E11's base factors at most {TOL_R0B:g} ({r0b:.3g})", r0b <= TOL_R0B)

    # ---------------- blocks rebuilt
    names = [r_[0] for r_ in RULES]
    changed_all = []
    for n in nets:
        net = ctx[n]
        Wn = {}
        for layer in block_layers:
            Wm = net.M0[layer].astype(np.float64)
            Wn[layer] = Wm / float(np.abs(Wm).max())
        for bi in subset:
            layer = blocks[bi][0]
            cc = to_codes(raw_c[n][bi], aq[n][layer], P)
            ce = to_codes(raw_e[n][bi], aq[n][layer], P)

            def rebuild(c_, e_, n=n, bi=bi, layer=layer):
                return rebuild_block(bi, blocks[bi], Wn[layer], c_, e_, dev, t_grid, laws, th_e11, P, e9.g_ref)

            rec = record_of(Z, n, bi)
            mine = rebuild(cc, ce)
            mine, cc, ce, changed = reconcile(rebuild, cc, ce, raw_c[n][bi], raw_e[n][bi], aq[n][layer], rec, mine,
                                              Wn[layer][blocks[bi][1]:blocks[bi][1] + P.tile,
                                                        blocks[bi][2]:blocks[bi][2] + blocks[bi][3]], laws, P)
            if changed:
                changed_all.append(f"{n} block {bi}: {len(changed)} code(s) {changed}")
            if not agrees(mine, rec):                # more codes at a boundary than the search covers: the run's codes, each
                import code_boundary                 # difference within 1e-3 codes of a boundary
                (rc, uc), (re_, ue) = code_boundary.run_codes(n, bi, blocks, aq[n], code_boundary.E14Config())
                far = [float(np.abs(u - np.floor(u) - 0.5)[a != b].max(initial=0.0)) for a, b, u in ((cc, rc, uc), (ce, re_, ue))]
                nd = int((cc != rc).sum() + (ce != re_).sum())
                rep.flag("blocks rebuilt with the run's DAC codes: every code that differs lies within 1e-3 codes of a rounding boundary",
                         max(far) <= 1e-3, f"{n} block {bi}: {nd} codes, farthest {max(far):.1e}")
                changed_all.append(f"{n} block {bi}: {nd} codes of the run (at most {max(far):.1e} codes from a boundary)")
                mine = rebuild(rc, re_)
            tag = f"{n} block {bi}"
            for k in ("fpr", "dec", "det", "dec_n", "K", "n_eval"):
                rep.exact(f"blocks rebuilt: {k} (counts, integer)", mine[k], rec[k], tag)
            rep.rel("blocks rebuilt: theta0, theta0 of the input-normalized rules, theta at the last t",
                    mine["theta"], rec["theta"], TOL_CODE, tag)
            rep.rel("blocks rebuilt: rho_w (direct and ratio)", np.concatenate([mine["rho_w"], mine["rho_wr"]]),
                    np.concatenate([rec["rho_w"], rec["rho_wr"]]), TOL_CODE, tag)
            rep.rel("blocks rebuilt: input statistics (n(x) mean, coefficient of variation, share of zeros)",
                    np.array([mine["nx_mean"], mine["nx_cv"], mine["x_zero"]]),
                    np.array([float(rec["nx_mean"]), float(rec["nx_cv"]), float(rec["x_zero"])]), TOL_CODE, tag)
    rep.note("(note) DAC codes set to their other neighbour at a rounding boundary", "; ".join(changed_all)
             if changed_all else "none needed")
    rep.note("(note) blocks rebuilt per network", f"{len(subset)} of {nb}: {subset}")
    rep.flag("records/detection.npz: keys are exactly those of the blocks of both networks",
             sorted(Z.files) == sorted(f"{n}__{bi}__{k}" for n in nets for bi in range(nb) for k in
                                       ("fpr", "dec", "det", "K", "n_eval", "dec_n", "theta", "nx_mean", "nx_cv",
                                        "rho_w", "rho_wr", "x_zero")))
    consistency(rep, Z, nets, nb, P, t_grid, names)

    # ---------------- tables from the detection records
    cells, rows_f = detection_tables(rep, run, P, t_grid, blocks, Z, nets, files)
    oracle_dev = max(abs(r_["fpr"] - P.fpr0) for r_ in rows_f if r_["kind"] == "oracle")
    rep.note("(note) R1: oracle false-alarm rate", f"within {oracle_dev:.4f} of FPR0 over every network, readout, "
             f"read treatment and t (theta0 from {P.n_cal} x K calibration values per block)")

    # ---------------- accuracy
    y = T["y"][acc_idx]
    n_img = len(y)
    n_chk = min(N_ACC_CHECK, n_img)
    first = acc_idx[:n_chk]
    D = {n: np.load(run / "records" / f"digital__{n}.npz") for n in nets}
    A = {(n, s): np.load(run / "records" / f"{n}__{s}.npz") for n in nets for s in P.acc_seeds}
    age_last = len(P.acc_t) - 1
    allowed_n = {}

    def compare_predictions(label, net, mats, dac, recs, where):
        """Predictions of the first accuracy images against a record. A prediction may differ where the
        top-2 logit margin is below MARGIN or below three times the distance between this float32 forward
        pass and the same pass in float64 (at least its median over the images): an 8-bit DAC at every layer
        turns a rounding difference of a layer input into a change of the logits."""
        lg = net.logits(T, first, net.prepare(mats), dac)
        lg64 = net.logits(T, first, net.prepare(mats, np.float64), dac)
        noise = np.abs(lg - lg64).max(axis=1)
        diff = lg.argmax(1) != recs
        free = margin_of(lg) < np.maximum(MARGIN, 3.0 * np.maximum(noise, np.median(noise)))
        rep.count(label, int((diff & ~free).sum()), n_chk, where)
        allowed_n[where] = (int(diff.sum()), float(np.median(noise)))

    for n in nets:
        net = ctx[n]
        for key, dac in (("float", None), ("float_dac", aq[n])):
            compare_predictions(f"accuracy: digital predictions (both networks), first {n_chk} images", net, net.M0,
                                dac, D[n][key][:n_chk], f"{n} {key}")
        variants = ("noise",) + (tuple(ACC_FAULTS) if n == MAIN else ())
        eff = effective_weights(net, 0, age_last, P, dev, variants)
        for v in variants:
            compare_predictions(f"accuracy: predictions of every variant (seed 0, last age), first {n_chk} images",
                                net, eff[v], aq[n], A[(n, 0)][f"{v}__{age_last}"][:n_chk], f"{n} {v}")
        del eff
    rep.note("(note) predictions differing from the records, allowed by the margin rule",
             "; ".join(f"{k}: {v[0]} (median float32-float64 logit difference {v[1]:.1e})"
                       for k, v in allowed_n.items()))
    if "float_all" in D[MAIN].files:
        for n in nets:
            net = ctx[n]
            lg = net.logits(T, np.arange(300), net.prepare(net.M0))
            diff = lg.argmax(1) != D[n]["float_all"][:300]
            rep.count("accuracy: float predictions on test images 0 ... 299 equal float_all (both networks)",
                      int((diff & (margin_of(lg) >= MARGIN)).sum()), 300, n)

    # accuracy.csv, acc_contrasts.csv
    rows_a, rows_ac, corr = [], [], {}
    for n in nets:
        for k in ("float", "float_dac"):
            c_ = D[n][k] == y
            rows_a.append(dict(network=n, variant=f"digital_{k}", seed="", t_rel="", correct=int(c_.sum()),
                               images=n_img, accuracy=float(c_.mean())))
        for s in P.acc_seeds:
            for key in A[(n, s)].files:
                if "__" not in key:
                    continue
                v, ai = key.split("__")
                c_ = A[(n, s)][key] == y
                corr[(n, v, s, int(ai))] = c_
                rows_a.append(dict(network=n, variant=v, seed=s, t_rel=P.acc_t[int(ai)], correct=int(c_.sum()),
                                   images=n_img, accuracy=float(c_.mean())))
    h, r = files["accuracy.csv"]
    compare_table(rep, "accuracy.csv", h, rows_a, r, ("network", "variant", "seed", "t_rel"),
                  abs_cols=("accuracy",), exact_cols=("correct", "images"))
    idx_i = np.random.default_rng(np.random.SeedSequence([P.seed_base, 13])).integers(0, n_img, (P.n_boot, n_img))
    boots = {}
    for n in nets:
        dac_ok = (D[n]["float_dac"] == y).astype(float)
        for ai, t in enumerate(P.acc_t):
            pairs = [("noise", "digital_dac")] + ([(f, "noise") for f in ACC_FAULTS] if n == MAIN else [])
            for a_, b_ in pairs:
                d = np.mean([corr[(n, a_, s, ai)].astype(float)
                             - (dac_ok if b_ == "digital_dac" else corr[(n, b_, s, ai)].astype(float))
                             for s in P.acc_seeds], axis=0)
                est = float(d.mean())
                boot = d[idx_i].mean(axis=1)
                jk = (d.sum() - d) / (n_img - 1)
                lo, hi = bca(boot, est, jk)
                boots[(n, a_, b_, ai)] = (est, boot, jk)
                rows_ac.append(dict(network=n, variant=a_, against=b_, t_rel=t, seeds=len(P.acc_seeds), diff=est,
                                    diff_lo=lo, diff_hi=hi, images_changed=int(np.sum(np.abs(d) > 0))))
    h, r = files["acc_contrasts.csv"]
    compare_table(rep, "acc_contrasts.csv", h, rows_ac, r, ("network", "variant", "against", "t_rel"),
                  abs_cols=("diff", "diff_lo", "diff_hi"), exact_cols=("seeds", "images_changed"))

    # primary claims
    tl = len(t_grid) - 1
    prim = []

    def claim(pid, est, boot, jk):
        lo, hi = bca(boot, est, jk)
        prim.append(dict(id=pid, estimate=est, lo=lo, hi=hi, p=bca_p(boot, est, jk)))

    for pid, rule in (("P1", "band_direct"), ("P2", "bandw_direct")):
        a, b = cells[(MAIN, rule, "per_time", tl)], cells[(MAIN, rule, "per_time", 0)]
        claim(pid, a[0] - b[0], a[1] - b[1], a[2] - b[2])
    a = cells[(MAIN, "innorm_direct", "per_time", 0)]
    claim("P3", a[0] - P.fpr0, a[1] - P.fpr0, a[2] - P.fpr0)
    a = cells[(MAIN, "band_direct", "per_time", tl, "dec")]
    b = cells[(MAIN, "innormcal_direct", "per_time", tl, "dec")]
    claim("P4", a[0] - b[0], a[1] - b[1], a[2] - b[2])
    for pid, a_, b_ in (("P5", "data_device_stuck", "noise"), ("P6", "data_column_open", "noise"),
                        ("P7", "noise", "digital_dac")):
        claim(pid, *boots[(MAIN, a_, b_, age_last)])
    for p_, a_ in zip(prim, holm([p_["p"] for p_ in prim])):
        p_["p_holm"] = float(a_)
    h, r = files["primary.csv"]
    compare_table(rep, "primary.csv", h, prim, r, ("id",), abs_cols=("estimate", "lo", "hi", "p", "p_holm"),
                  other=("claim",))
    rep.flag("primary.csv: seven claims P1 ... P7 with a claim text each",
             [x["id"] for x in r] == [f"P{i}" for i in range(1, 8)] and all(x["claim"] for x in r))
    claims = {x["id"]: x["claim"] for x in r}
    rep.flag("primary.csv: the claims name the rules, read treatment and times of the protocol",
             "band_direct" in claims["P1"] and "bandw_direct" in claims["P2"] and "innorm_direct" in claims["P3"]
             and "band_direct" in claims["P4"] and "innormcal_direct" in claims["P4"]
             and "data_device_stuck" in claims["P5"] and "data_column_open" in claims["P6"]
             and "digital_dac" in claims["P7"] and all("per_time" in claims[k] for k in ("P1", "P2", "P3", "P4")))

    # ---------------- log (R0, R2, R4)
    if not log_path.exists():
        rep.flag(f"log {relpath(log_path)} present", False)
    else:
        lg_ = read_log(log_path)
        m_ = re.match(r"E14 run (\S+) starting \(smoke=(\w+), (\d+) jobs, (\d+) rules, (\d+) time points\)", lg_[0])
        rep.flag("log: first line states run, smoke flag, jobs, rules and time points of the plan",
                 bool(m_) and m_.group(1) == cfgj["runstamp"] and (m_.group(2) == "True") == smoke
                 and int(m_.group(3)) == len(exp_jobs) and int(m_.group(4)) == len(RULES)
                 and int(m_.group(5)) == len(t_grid))
        tags = {"__".join(map(str, j)) for j in exp_jobs}
        got = {mm.group(1) for mm in (re.match(r"job (\S+) (done|kept) \(", s) for s in lg_) if mm}
        rep.flag("log: one line for every job of the plan", got == tags, f"{sorted(got ^ tags)}")
        for n in nets:
            mm = [re.match(rf"R0a {n}: reference logits, largest relative difference (\S+), argmax equal (\d+) of "
                           rf"(\d+)", s) for s in lg_]
            mm = [x for x in mm if x]
            rep.flag(f"R0a {n} (log): relative difference at most {TOL_R0A:g}, every argmax equal",
                     len(mm) == 1 and float(mm[0].group(1)) <= TOL_R0A and mm[0].group(2) == mm[0].group(3)
                     and int(mm[0].group(3)) == r0a[n][2], n)
        mm = [re.match(r"R0b: largest difference to E11's base factors (\S+)", s) for s in lg_]
        mm = [x for x in mm if x]
        rep.flag("R0b (log): the value equals the one recomputed here" + ("" if smoke else f" and is at most {TOL_R0B:g}"),
                 len(mm) == 1 and abs(float(mm[0].group(1)) - r0b) <= 5e-4 * max(1.0, abs(r0b)) + 1e-9
                 and (smoke or float(mm[0].group(1)) <= TOL_R0B))
        rep.flag("R0c (log): the block builder reproduces E9's builder", "R0c: program_block equals E9's build: True"
                 in lg_)
        rep.flag("R2 (log): two blocks recomputed from scratch, counts equal" if P.r2_blocks == 2 else
                 f"R2 (log): {P.r2_blocks} block recomputed from scratch, counts equal",
                 f"R2: {min(P.r2_blocks, nb)} blocks recomputed, counts equal: True" in lg_ and meta["r2"] is True)
        rep.note("(note) R2 here", f"blocks {sorted(range(min(P.r2_blocks, nb)))} of {MAIN} rebuilt and compared in "
                 "the blocks rebuilt items")
        d_lines = [re.match(r"R0d (\w+): float accuracy on all (\d+) test images (\S+) \(training log (\S+)\)", s)
                   for s in lg_]
        d_lines = [x for x in d_lines if x]
        if smoke:
            rep.flag("R0d (log): not part of a smoke run", not d_lines)
        else:
            for n in nets:
                ref_acc = float(ctx[n].R["test_accuracy"])
                acc_all = float((D[n]["float_all"] == T["y"]).mean())
                ml = [x for x in d_lines if x.group(1) == n]
                rep.flag(f"R0d {n}: float accuracy on all {len(T['y'])} test images equals the training log "
                         f"({acc_all:.4f}, {ref_acc:.4f})", round(acc_all, 4) == round(ref_acc, 4) and len(ml) == 1
                         and abs(float(ml[0].group(3)) - acc_all) < 5.1e-5 and int(ml[0].group(2)) == len(T["y"]))
        # R4: log lines against the tables
        fpr_lines = [re.match(r"fpr (\w+) (\w+) t/t0 (\S+): (\S+) \((\S+) to (\S+)\), blocks above budget (\d+)", s)
                     for s in lg_]
        fpr_lines = [x for x in fpr_lines if x]
        exp = [r_ for r_ in rows_f if r_["network"] == MAIN and r_["read"] == "per_time" and r_["rule"] in
               ("band_direct", "innormcal_direct", "innorm_direct", "const_t0_direct")]
        ok_f = len(fpr_lines) == len(exp)
        bad_f = 0
        for x, r_ in zip(fpr_lines, exp):
            vals = [float(x.group(i)) for i in (4, 5, 6)]
            good = (x.group(1) == r_["network"] and x.group(2) == r_["rule"] and float(x.group(3)) == r_["t_rel"]
                    and all(abs(a - b) <= 5.1e-5 for a, b in zip(vals, (r_["fpr"], r_["fpr_lo"], r_["fpr_hi"])))
                    and int(x.group(7)) == r_["blocks_above_budget"])
            bad_f += int(not good)
        rep.count("R4: the fpr lines of the log equal the rows of fpr.csv", bad_f + (0 if ok_f else 1),
                  max(len(exp), 1), f"{len(fpr_lines)} lines, {len(exp)} expected")
        p_lines = [re.match(r"(P\d) (.*): (\S+) \((\S+) to (\S+)\), p (\S+), Holm (\S+)$", s) for s in lg_]
        p_lines = [x for x in p_lines if x]
        bad_p = 0
        for x, r_ in zip(p_lines, prim):
            vals = [float(x.group(i)) for i in (3, 4, 5, 6, 7)]
            mine_v = [r_["estimate"], r_["lo"], r_["hi"], r_["p"], r_["p_holm"]]
            bad_p += int(not (x.group(1) == r_["id"] and x.group(2) == claims[r_["id"]]
                              and all(abs(a - b) <= 5.1e-5 for a, b in zip(vals, mine_v))))
        rep.count("R4: the P1 ... P7 lines of the log equal primary.csv", bad_p + (0 if len(p_lines) == 7 else 1), 7,
                  f"{len(p_lines)} lines")
        rep.flag("log: the run finished", bool(re.match(rf"E14 run {re.escape(cfgj['runstamp'])} finished \(", lg_[-1])))
        rep.flag("log: a line for the timing of laws, inputs and the detection job",
                 any(s.startswith("laws ") and "block inputs" in s and "detection job" in s for s in lg_))

    lines, ok = rep.lines()
    say("#")
    for ln in lines:
        say(ln)
    say(f"R3 independent check: {'PASS' if ok else 'FAIL'}")
    (run / "independent_check.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"# report written to {relpath(run / 'independent_check.txt')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
