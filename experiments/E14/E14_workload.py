#!/usr/bin/env python3
"""E14: the band on the blocks of a trained network, with the network's own activations, and
the accuracy cost of faults the band can and cannot see.

The network is a ResNet-18 trained on CIFAR-10 once, with a fixed seed (E14_train_resnet18.py);
its weights are frozen and identified by their SHA-256. Every convolution is an im2col matrix
(rows = input channel x kernel position, columns = output channels) tiled into 128 x 128 tiles.
  - Networks: the conventionally trained network ("plain") and the same network retrained for
    analog deployment with forward noise and per-layer clipping at 2.5 standard deviations
    (E14_finetune_hwa.py, "hwa", the main network). Both are mapped with the largest weight
    magnitude of each layer at the full device range (for hwa, its clipping value).
  - Detection: blocks are full tiles (128 rows; 128 columns, or 64 in layer1) of the convolutions
    with at least 128 rows; four per layer, drawn with a fixed seed. Each block gets E11's
    checksum code (m = 16, c = 1), is programmed under E11's main measured model (hermes1,
    g_min 0.05) and read at E11's time points with both of E11's read treatments. Its inputs are
    the layer's inputs in the trained network (8-bit DAC, full scale at the 99.9th percentile of
    the layer input over calibration images): calibration inferences from 500 images and
    evaluation inferences from 500 others. The band takes theta0 from the block at t0 and rho(t)
    from E11's law; it is compared with the input-normalized band, with E11's synthetic theta0,
    with constant tolerances and with per-time calibration.
  - Faults of one group of each block: a stuck data device, eight stuck data devices, an open
    data column, a stuck checksum device, an open checksum column.
  - Accuracy: all layers mapped (8-bit inputs, per-layer drift compensation from the summed
    device current), on 2000 test images, at four ages and three device draws; the same with
    one stuck data device, eight stuck data devices or one open data column in every tile.

Run from the project root:

    python experiments/E14/E14_workload.py              (full run)
    python experiments/E14/E14_workload.py --smoke      (pipeline check)
    python experiments/E14/E14_workload.py --resume results/E14/<runstamp>

Outputs per run: results/E14/<runstamp>/{config.json, layers.csv, blocks.csv, fpr.csv,
deciles.csv, detection.csv, accuracy.csv, acc_contrasts.csv, primary.csv,
records/<job>.npz, partial/<job>.json}, logs/E14/E14_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402

from E3_1_backtest_scale import LIB_MODULES, bca_interval, percentile_interval  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E10_detection_bound import var_parts  # noqa: E402
from E9_measured_statistics import build, group_defect, streams, t_grid_of  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import bca_p, build_laws  # noqa: E402
from E14_config import (ACC_FAULTS, DET_FAULTS, INPUT_SHA256, MAIN, NETWORKS, READS, RULES, SCRIPT_SHA256,  # noqa: E402
                        E14Config)

DATA = ROOT / "data" / "E14"
E11_RUN = ROOT / "results" / "E11" / "20261220_1107"
READOUTS = ("direct", "ratio")


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------

def layer_specs(W):
    """Mapped layers in forward order: name -> (weight key, kernel, stride, pad, rows, cols)."""
    specs = {"conv1": ("conv1.weight", 3, 1, 1)}
    for li, st in ((1, 1), (2, 2), (3, 2), (4, 2)):
        for b in (0, 1):
            p = f"layer{li}.{b}"
            s = st if b == 0 else 1
            specs[p + ".conv1"] = (p + ".conv1.weight", 3, s, 1)
            specs[p + ".conv2"] = (p + ".conv2.weight", 3, 1, 1)
            if p + ".shortcut.0.weight" in W:
                specs[p + ".shortcut"] = (p + ".shortcut.0.weight", 1, s, 0)
    specs["linear"] = ("linear.weight", 1, 1, 0)
    out = {}
    for n, (key, k, s, pad) in specs.items():
        w = W[key]
        rows = w.shape[1] * (k * k if w.ndim == 4 else 1)
        out[n] = (key, k, s, pad, rows, w.shape[0])
    return out


def as_matrix(w):
    """rows x cols matrix of a weight: rows ordered (input channel, ky, kx), as in im2col."""
    return w.reshape(w.shape[0], -1).T.astype(np.float32)


def im2col(x, k, stride, pad):
    n, c, h, wd = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else x
    ho = (h + 2 * pad - k) // stride + 1
    wo = (wd + 2 * pad - k) // stride + 1
    s = xp.strides
    cols = np.lib.stride_tricks.as_strided(xp, (n, c, k, k, ho, wo),
                                           (s[0], s[1], s[2], s[3], s[2] * stride, s[3] * stride))
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * ho * wo, c * k * k), ho, wo


def bn(x, W, p):
    g, b, m, v = W[p + ".weight"], W[p + ".bias"], W[p + ".running_mean"], W[p + ".running_var"]
    return ((x - m[None, :, None, None]) / np.sqrt(v[None, :, None, None] + 1e-5) * g[None, :, None, None]
            + b[None, :, None, None]).astype(np.float32)


def quant(x, a, bits, signed):
    if signed:
        lv = 2 ** (bits - 1) - 1
        return (np.round(np.clip(x / a, -1.0, 1.0) * lv) / lv * a).astype(np.float32)
    lv = 2 ** bits - 1
    return (np.round(np.clip(x / a, 0.0, 1.0) * lv) / lv * a).astype(np.float32)


def forward(x, W, M, specs, aq=None, bits=8, hook=None):
    """Logits of a batch. M: layer name -> rows x cols matrix. aq: layer name -> DAC full scale
    (None: no input quantization). hook(name, input) sees every mapped layer's input."""
    def lay(name, inp):
        if hook is not None:
            hook(name, inp)
        if aq is not None:
            inp = quant(inp, aq[name], bits, name == "conv1")
        _, k, s, pad, _, cols = specs[name]
        if name == "linear":
            return inp @ M[name] + W["linear.bias"]
        col, ho, wo = im2col(inp, k, s, pad)
        return (col @ M[name]).reshape(inp.shape[0], ho, wo, cols).transpose(0, 3, 1, 2)

    x = np.maximum(bn(lay("conv1", x), W, "bn1"), 0)
    for li in (1, 2, 3, 4):
        for b in (0, 1):
            p = f"layer{li}.{b}"
            o = np.maximum(bn(lay(p + ".conv1", x), W, p + ".bn1"), 0)
            o = bn(lay(p + ".conv2", o), W, p + ".bn2")
            sc = x if (p + ".shortcut") not in specs else bn(lay(p + ".shortcut", x), W, p + ".shortcut.1")
            x = np.maximum(o + sc, 0)
    x = x.mean(axis=(2, 3))
    return lay("linear", x)


def images(T, R, idx):
    x = T["x"][idx].astype(np.float32) / 255.0
    return ((x - R["mean"][None, None, None, :]) / R["std"][None, None, None, :]).transpose(0, 3, 1, 2).astype(np.float32)


def predict(W, M, specs, T, R, idx, batch, aq=None, bits=8):
    out = []
    for i in range(0, len(idx), batch):
        out.append(forward(images(T, R, idx[i:i + batch]), W, M, specs, aq, bits).argmax(axis=1))
    return np.concatenate(out).astype(np.int8)


def load_inputs(net):
    W = {k: v for k, v in np.load(DATA / NETWORKS[net][0]).items()}
    T = dict(np.load(DATA / "test_set.npz"))
    R = dict(np.load(DATA / NETWORKS[net][1]))
    return W, T, R


def mapping_scale(w_mat):
    """The largest weight magnitude of the layer goes to the full device range."""
    return float(np.abs(w_mat).max())


def splits(e14, n_test):
    perm = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 1])).permutation(n_test)
    a, b = e14.n_cal_img, e14.n_cal_img + e14.n_eval_img
    return perm[:a], perm[a:b], perm[b:b + e14.n_acc_img]


# ---------------------------------------------------------------------------
# DAC full scales and block inputs
# ---------------------------------------------------------------------------

def dac_scales(W, M, specs, T, R, idx, e14):
    """Full scale of every mapped layer input: the quantile e14.act_quantile (method 'higher') of
    its values over the images idx (of |x| for the first convolution), exactly, via top-k."""
    keep = {n: [] for n in specs}
    count = {n: 0 for n in specs}

    def hook(name, inp):
        v = np.abs(inp).ravel() if name == "conv1" else inp.ravel()
        count[name] += v.size
        keep[name].append(v)

    sizes = {}
    for i in range(0, len(idx), e14.batch):
        forward(images(T, R, idx[i:i + e14.batch]), W, M, specs, None, e14.dac_bits, hook)
        if not sizes:
            sizes = {n: count[n] // min(e14.batch, len(idx)) for n in specs}
        for n in specs:                  # keep only what can reach the top of the whole set
            N_all = sizes[n] * len(idx)
            k_top = N_all - int(math.ceil(e14.act_quantile * (N_all - 1)))
            v = np.concatenate(keep[n])
            if v.size > k_top:
                v = np.partition(v, v.size - k_top)[v.size - k_top:]
            keep[n] = [v]
    aq = {}
    for n in specs:
        N_all = count[n]
        k_top = N_all - int(math.ceil(e14.act_quantile * (N_all - 1)))
        v = np.sort(keep[n][0])
        aq[n] = float(v[v.size - k_top])
    return aq


def detection_layers(specs, e14):
    return [n for n, sp in specs.items() if n not in ("conv1", "linear") and sp[4] >= e14.tile]


def choose_blocks(specs, e14):
    """Blocks: (layer, row offset, column offset, columns), four full tiles per detection layer."""
    out = []
    for li, n in enumerate(detection_layers(specs, e14)):
        rows, cols = specs[n][4], specs[n][5]
        cb = min(e14.tile, cols)
        tiles = [(r, c) for r in range(rows // e14.tile) for c in range(cols // cb)]
        rng = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 2, li]))
        pick = rng.choice(len(tiles), size=min(e14.blocks_per_layer, len(tiles)), replace=False)
        for t_ in sorted(pick):
            out.append((n, tiles[t_][0] * e14.tile, tiles[t_][1] * cb, cb))
    return out


def sample_positions(blocks, specs, hw, n_img, n, e14, part):
    """Per block: n (image, output row, output column) triples drawn without replacement."""
    out = []
    for bi, (n_, r0, c0, cb) in enumerate(blocks):
        ho, wo = hw[n_]
        rng = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 3, bi, part]))
        flat = rng.choice(n_img * ho * wo, size=n, replace=False)
        out.append(np.stack([flat // (ho * wo), (flat // wo) % ho, flat % wo], axis=1))
    return out


def block_inputs(W, M, specs, T, R, idx, blocks, pos, aq, e14):
    """DAC codes (uint8) of the block inputs: the layer inputs of the trained network."""
    by_layer = {}
    for bi, (n_, r0, c0, cb) in enumerate(blocks):
        by_layer.setdefault(n_, []).append(bi)
    X = [np.zeros((len(p), e14.tile), np.uint8) for p in pos]
    lv = 2 ** e14.dac_bits - 1
    for i0 in range(0, len(idx), e14.batch):
        n_b = len(idx[i0:i0 + e14.batch])

        def hook(name, inp):
            if name not in by_layer:
                return
            _, k, s, pad, _, _ = specs[name]
            xp = np.pad(inp, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else inp
            for bi in by_layer[name]:
                p = pos[bi]
                sel = np.nonzero((p[:, 0] >= i0) & (p[:, 0] < i0 + n_b))[0]
                if sel.size == 0:
                    continue
                j = np.arange(blocks[bi][1], blocks[bi][1] + e14.tile)
                ch, ky, kx = j // (k * k), (j // k) % k, j % k
                img = (p[sel, 0] - i0)[:, None]
                vals = xp[img, ch[None, :], (p[sel, 1] * s)[:, None] + ky[None, :], (p[sel, 2] * s)[:, None] + kx[None, :]]
                X[bi][sel] = np.round(np.clip(vals / aq[name], 0.0, 1.0) * lv).astype(np.uint8)

        forward(images(T, R, idx[i0:i0 + e14.batch]), W, M, specs, None, e14.dac_bits, hook)
    return X


def output_sizes(W, M, specs, T, R, idx):
    hw = {}

    def hook(name, inp):
        if inp.ndim == 4:
            _, k, s, pad, _, _ = specs[name]
            hw[name] = ((inp.shape[2] + 2 * pad - k) // s + 1, (inp.shape[3] + 2 * pad - k) // s + 1)

    forward(images(T, R, idx[:1]), W, M, specs, None, 8, hook)
    return hw


# ---------------------------------------------------------------------------
# one block
# ---------------------------------------------------------------------------

def program_block(Wb, dev, g_min, m, c, rng_dev, g_ref):
    """E9's array construction for given weights: checksum values, programmed devices, drift
    exponents, reference cell (same draws in the same order as E9's build after its weights)."""
    R, C = Wb.shape
    K = C // m
    U = np.clip((c / m) * Wb.reshape(R, K, m).sum(axis=2), -1.0, 1.0)
    V = np.concatenate([Wb, U], axis=1)
    gt_p = g_min + (1.0 - g_min) * np.maximum(V, 0.0)
    gt_n = g_min + (1.0 - g_min) * np.maximum(-V, 0.0)
    xi_p, xi_n, ze_p, ze_n = rng_dev.standard_normal((4, R, C + K))
    x_ref, z_ref = rng_dev.standard_normal(2)
    return {"gp": dev.program(gt_p, xi_p), "gn": dev.program(gt_n, xi_n),
            "nup": dev.drift_nu(gt_p, ze_p), "nun": dev.drift_nu(gt_n, ze_n),
            "gr": float(dev.program(np.array(g_ref), x_ref)),
            "nur": float(dev.drift_nu(np.array(g_ref), z_ref)), "gt_p": gt_p}


def far(tg, g_min):
    return np.where(tg - g_min < 1.0 - tg, 1.0, g_min)


def fault_sites(bi, R, K, m, e14):
    rng = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 7, bi]))
    g = int(rng.integers(K))
    i1, j1 = int(rng.integers(R)), int(rng.integers(m))
    cells = rng.choice(R * m, size=e14.group8, replace=False)
    return g, i1, g * m + j1, cells // m, g * m + cells % m


def run_block(bi, block, Wn, Xc, Xe, dev, t_grid, lw, theta_e11, e9, e14):
    """Counts of one block: false alarms per rule, read treatment and time; per input-norm decile;
    detections of the faults of one group."""
    n_, r0, c0, cb = block
    m, c = e14.m, e14.c
    lam = c / m
    Wb = Wn[r0:r0 + e14.tile, c0:c0 + cb].astype(np.float64)
    R, C = Wb.shape
    K = C // m
    rd, rr, ri = [np.random.default_rng(s) for s in np.random.SeedSequence([e14.seed_base, 4, bi]).spawn(3)]
    arr = program_block(Wb, dev, e14.g_min, m, c, rd, e9.g_ref)
    Xc = Xc.astype(np.float64) / (2 ** e14.dac_bits - 1)
    Xe = Xe.astype(np.float64) / (2 ** e14.dac_bits - 1)
    XXc, XXe = Xc * Xc, Xe * Xe
    nxc = np.sqrt(XXc.sum(axis=1, keepdims=True) / (R / 3.0))
    nxe = np.sqrt(XXe.sum(axis=1, keepdims=True) / (R / 3.0))
    g_f, i1, col1, i8, col8 = fault_sites(bi, R, K, m, e14)
    tg = arr["gt_p"]
    nT = len(t_grid)
    S = {}          # (trt, set) -> list over t of residuals (n x K); fault residuals of group g_f
    F = {}
    scale = []
    g0_read = None
    for ti, t in enumerate(t_grid):
        Gp = dev.drifted(arr["gp"], arr["nup"], t)
        Gn = dev.drifted(arr["gn"], arr["nun"], t)
        L_off = Gp - Gn
        D_off = group_defect(L_off, m, c, C)
        e_p, e_n = rr.standard_normal((2,) + Gp.shape)
        Gp_rd = dev.read(arr["gp"], Gp, t, e_p)
        Gn_rd = dev.read(arr["gn"], Gn, t, e_n)
        L = Gp_rd - Gn_rd
        D = group_defect(L, m, c, C)
        Fr = float(dev.read_factor(t))
        vp_ = (np.abs(Gp) * dev.q_read(arr["gp"]) * Fr) ** 2
        vn_ = (np.abs(Gn) * dev.q_read(arr["gn"]) * Fr) ** 2
        vc = vp_ + vn_
        Vn = vc[:, C:] + lam ** 2 * vc[:, :C].reshape(-1, K, m).sum(axis=2)
        Gr = dev.drifted(np.array(arr["gr"]), np.array(arr["nur"]), t)
        gr_read = float(dev.read(np.array(arr["gr"]), Gr, t, rr.standard_normal()))
        if ti == 0:
            g0_read = gr_read
        scale.append(g0_read / gr_read)
        zc = ri.standard_normal((Xc.shape[0], K))
        ze = ri.standard_normal((Xe.shape[0], K))
        S.setdefault(("per_time", "c"), []).append(Xc @ D)
        S.setdefault(("per_time", "e"), []).append(Xe @ D)
        S.setdefault(("per_inference", "c"), []).append(Xc @ D_off + np.sqrt(XXc @ Vn) * zc)
        S.setdefault(("per_inference", "e"), []).append(Xe @ D_off + np.sqrt(XXe @ Vn) * ze)
        # row-defect changes of group g_f: (per time, noise-free, read variance)
        z0 = np.zeros(R)
        fd = {}
        a, b_, v_ = z0.copy(), z0.copy(), z0.copy()
        s1 = float(far(tg[i1, col1], e14.g_min))
        a[i1], b_[i1], v_[i1] = -lam * (s1 - Gp_rd[i1, col1]), -lam * (s1 - Gp[i1, col1]), -lam ** 2 * vp_[i1, col1]
        fd["data_device_stuck"] = (a, b_, v_)
        a, b_, v_ = z0.copy(), z0.copy(), z0.copy()
        s8 = far(tg[i8, col8], e14.g_min)
        np.add.at(a, i8, -lam * (s8 - Gp_rd[i8, col8]))
        np.add.at(b_, i8, -lam * (s8 - Gp[i8, col8]))
        np.add.at(v_, i8, -lam ** 2 * vp_[i8, col8])
        fd["data_group8_stuck"] = (a, b_, v_)
        fd["data_column_open"] = (lam * L[:, col1], lam * L_off[:, col1], -lam ** 2 * vc[:, col1])
        a, b_, v_ = z0.copy(), z0.copy(), z0.copy()
        sc_ = float(far(tg[i1, C + g_f], e14.g_min))
        a[i1], b_[i1], v_[i1] = sc_ - Gp_rd[i1, C + g_f], sc_ - Gp[i1, C + g_f], -vp_[i1, C + g_f]
        fd["checksum_device_stuck"] = (a, b_, v_)
        fd["checksum_column_open"] = (-L[:, C + g_f], -L_off[:, C + g_f], -vc[:, C + g_f])
        for f_ in DET_FAULTS:
            a, b_, v_ = fd[f_]
            F.setdefault((f_, "per_time"), []).append(Xe @ (D[:, g_f] + a))
            F.setdefault((f_, "per_inference"), []).append(
                Xe @ (D_off[:, g_f] + b_) + np.sqrt(np.maximum(XXe @ (Vn[:, g_f] + v_), 0.0)) * ze[:, g_f])
    scale = np.array(scale)
    # block-aware rho: E11's per-value tables on this block's weights and calibration inputs
    w3 = Wb.reshape(R, K, m)
    U2 = np.clip(lam * w3.sum(axis=2), -1.0, 1.0)
    v = lw["v"]
    s2 = []
    for ti in range(nT):
        h = lw["h"][ti]
        mu = np.interp(U2, v, h) - lam * np.interp(w3, v, h).sum(axis=2)
        var = var_parts(lw["ve"][ti], v, w3, U2, lam, 1, False)
        s2.append(float(((Xc @ mu) ** 2).mean() + (XXc @ var).mean()))
    rho_w = np.sqrt(np.array(s2) / s2[0])
    kr = np.asarray(lw["sig_r"], float) / np.asarray(lw["sig_d"], float)
    rho_wr = rho_w * kr / kr[0]
    q = 1.0 - e14.fpr0
    nR = len(RULES)
    fpr = np.zeros((nR, len(READS), nT), np.int64)
    dec = np.zeros((nR, len(READS), nT, e14.n_deciles), np.int64)
    det = np.zeros((len(DET_FAULTS), nR, len(READS), nT), np.int64)
    theta = {}
    edges = np.quantile(nxe[:, 0], np.linspace(0, 1, e14.n_deciles + 1)[1:-1])
    dbin = np.searchsorted(edges, nxe[:, 0], side="right")
    for ki, trt in enumerate(READS):
        for ro in READOUTS:
            sc_t = scale if ro == "ratio" else np.ones(nT)
            stc = [sc_t[ti] * S[(trt, "c")][ti] for ti in range(nT)]
            ste = [sc_t[ti] * S[(trt, "e")][ti] for ti in range(nT)]
            th_b = float(np.quantile(np.abs(stc[0]), q))
            th_i = float(np.quantile(np.abs(stc[0]) / np.where(nxc > 0, nxc, 1.0), q))
            th_eol = float(np.quantile(np.abs(stc[-1]), q))
            theta[(trt, ro)] = (th_b, th_i, th_eol)
            for ri_, (name, ro_, kind) in enumerate(RULES):
                if ro_ != ro:
                    continue
                for ti in range(nT):
                    if kind == "band":
                        thr = th_b * lw["base"][(f"band_{ro}", trt)][ti]
                    elif kind == "bandw":
                        thr = th_b * (rho_w[ti] if ro == "direct" else rho_wr[ti])
                    elif kind == "innormcal":
                        thr = th_i * lw["base"][(f"innorm_{ro}", trt)][ti] * nxe
                    elif kind == "innorm":
                        thr = theta_e11[("innorm", trt)] * lw["base"][(f"innorm_{ro}", trt)][ti] * nxe
                    elif kind == "bandsyn":
                        thr = theta_e11[("plain", trt)] * lw["base"][(f"band_{ro}", trt)][ti]
                    elif kind == "const_t0":
                        thr = th_b
                    elif kind == "const_eol":
                        thr = th_eol
                    else:
                        thr = float(np.quantile(np.abs(stc[ti]), q))
                    ex = np.abs(ste[ti]) > thr
                    fpr[ri_, ki, ti] = int(ex.sum())
                    dec[ri_, ki, ti] = np.bincount(dbin, weights=ex.sum(axis=1), minlength=e14.n_deciles).astype(np.int64)
                    thr0 = thr[:, 0] if np.ndim(thr) else thr
                    for fi, f_ in enumerate(DET_FAULTS):
                        det[fi, ri_, ki, ti] = int((np.abs(sc_t[ti] * F[(f_, trt)][ti]) > thr0).sum())
    return {"fpr": fpr, "dec": dec, "det": det, "K": K, "n_eval": Xe.shape[0],
            "dec_n": np.bincount(dbin, minlength=e14.n_deciles) * K,
            "theta": np.array([theta[(trt, ro)] for trt in READS for ro in READOUTS]),
            "nx_mean": float(nxe.mean()), "nx_cv": float(nxe.std() / nxe.mean()), "rho_w": rho_w, "rho_wr": rho_wr,
            "x_zero": float((Xe == 0).mean())}


# ---------------------------------------------------------------------------
# accuracy
# ---------------------------------------------------------------------------

def effective_layers(W, specs, seed, ti, t, variants, dev, tot0, e14):
    """Effective weights of every mapped layer at time index ti: {variant: {layer: rows x cols}}.
    tot0[(layer, variant)] holds the summed device current at t0 (filled at ti = 0)."""
    out = {v: {} for v in variants}
    g_min = e14.g_min
    for li, (n_, sp) in enumerate(specs.items()):
        Wm = as_matrix(W[sp[0]]).astype(np.float64)
        s_l = mapping_scale(Wm)
        V = np.clip(Wm / s_l, -1.0, 1.0)
        rows, cols = V.shape
        gt_p = g_min + (1.0 - g_min) * np.maximum(V, 0.0)
        gt_n = g_min + (1.0 - g_min) * np.maximum(-V, 0.0)
        rng = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 9, seed, li]))
        xi_p, xi_n, ze_p, ze_n = rng.standard_normal((4, rows, cols))
        gp, gn = dev.program(gt_p, xi_p), dev.program(gt_n, xi_n)
        nup, nun = dev.drift_nu(gt_p, ze_p), dev.drift_nu(gt_n, ze_n)
        del xi_p, xi_n, ze_p, ze_n
        sites = acc_sites(rows, cols, seed, li, e14)
        rr = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 12, seed, li, ti]))
        e_p, e_n = rr.standard_normal((2, rows, cols))
        Gp = dev.read(gp, dev.drifted(gp, nup, t), t, e_p)
        Gn = dev.read(gn, dev.drifted(gn, nun, t), t, e_n)
        for v in variants:
            Gp_v, Gn_v = Gp, Gn
            if v != "noise":
                Gp_v, Gn_v = Gp.copy(), Gn.copy()
                if v == "data_device_stuck":
                    i_, j_ = sites["cell"]
                    Gp_v[i_, j_] = far(gt_p[i_, j_], g_min)
                elif v == "data_group8_stuck":
                    i_, j_ = sites["group8"]
                    Gp_v[i_, j_] = far(gt_p[i_, j_], g_min)
                else:
                    for (ra, rb, j_) in sites["column"]:
                        Gp_v[ra:rb, j_] = 0.0
                        Gn_v[ra:rb, j_] = 0.0
            tot = float((Gp_v + Gn_v).sum())
            if ti == 0:
                tot0[(n_, v)] = tot
            alpha = tot0[(n_, v)] / tot
            out[v][n_] = ((Gp_v - Gn_v) * (alpha * s_l / (1.0 - g_min))).astype(np.float32)
    return out


def acc_sites(rows, cols, seed, li, e14):
    """Fault sites of every tile of a layer: one device, eight devices of one group, one column."""
    rng = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 10, seed, li]))
    T_ = e14.tile
    ci, cj, gi, gj, col = [], [], [], [], []
    for ra in range(0, rows, T_):
        rb = min(ra + T_, rows)
        for ca in range(0, cols, T_):
            cbb = min(ca + T_, cols)
            ci.append(ra + int(rng.integers(rb - ra)))
            cj.append(ca + int(rng.integers(cbb - ca)))
            n_g = max(1, (cbb - ca) // e14.m)
            g = int(rng.integers(n_g))
            ga, gb = ca + g * e14.m, min(ca + (g + 1) * e14.m, cbb)
            nc = (rb - ra) * (gb - ga)
            cells = rng.choice(nc, size=min(e14.group8, nc), replace=False)
            gi += list(ra + cells // (gb - ga))
            gj += list(ga + cells % (gb - ga))
            col.append((ra, rb, ca + int(rng.integers(cbb - ca))))
    return {"cell": (np.array(ci), np.array(cj)), "group8": (np.array(gi), np.array(gj)), "column": col}


def acc_job(job, e14, smoke):
    """('digital', network) or (network, seed): predictions on the accuracy images."""
    net = job[1] if job[0] == "digital" else job[0]
    W, T, R = load_inputs(net)
    specs = layer_specs(W)
    M0 = {n: as_matrix(W[sp[0]]) for n, sp in specs.items()}
    cal_idx, _, acc_idx = splits(e14, len(T["y"]))
    aq = dac_scales(W, M0, specs, T, R, cal_idx, e14)
    dev = MODELS[e14.model]
    out = {}
    t0 = time.perf_counter()
    if job[0] == "digital":
        out["float"] = predict(W, M0, specs, T, R, acc_idx, e14.batch)
        out["float_dac"] = predict(W, M0, specs, T, R, acc_idx, e14.batch, aq, e14.dac_bits)
        if not smoke:
            out["float_all"] = predict(W, M0, specs, T, R, np.arange(len(T["y"])), e14.batch)
        lg = forward(images(T, R, np.arange(R["logits"].shape[0])), W, M0, specs)
        out["ref_logit_rel"] = np.array(float(np.abs(lg - R["logits"]).max() / np.abs(R["logits"]).max()))
        out["ref_argmax_equal"] = np.array(int((lg.argmax(1) == R["logits"].argmax(1)).sum()))
        out["aq"] = np.array([aq[n] for n in specs])
    else:
        seed = job[1]
        variants = ("noise",) + (ACC_FAULTS if net == MAIN else ())
        tot0 = {}
        for ti, t in enumerate(e14.acc_t):
            eff = effective_layers(W, specs, seed, ti, t, variants, dev, tot0, e14)
            for v in variants:
                out[f"{v}__{ti}"] = predict(W, eff[v], specs, T, R, acc_idx, e14.batch, aq, e14.dac_bits)
            del eff
    out["seconds"] = np.array(time.perf_counter() - t0)
    return out


# ---------------------------------------------------------------------------
# intervals
# ---------------------------------------------------------------------------

def ratio_ci(num, den, idx, e14):
    """Ratio of sums over units, BCa interval over units (resampling idx: n_boot x units)."""
    est = num.sum() / den.sum()
    boot = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    jk = (num.sum() - num) / (den.sum() - den)
    lo, hi = bca_interval(boot, est, [jk], e14.level)
    plo, phi = percentile_interval(boot, e14.level)
    return float(est), lo, hi, plo, phi, boot, jk


def file_hashes(paths):
    return {str(p.relative_to(ROOT)): (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None)
            for p in paths}


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - r) * pvals[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def detection_job(e14, smoke, t_grid):
    e9, e11 = E9Config(), E11Config()
    if smoke:
        e9 = dataclasses.replace(e9, law_rows=40_000)
        e11 = dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
    t0_ = time.perf_counter()
    lw = build_laws(0, E11_VARIANTS[0], e9, e11, t_grid)
    t_laws = time.perf_counter() - t0_
    theta_e11 = {}
    with open(E11_RUN / "calibration.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["variant"] == "hermes1" and row["class"] in ("plain", "innorm"):
                theta_e11[(row["class"], row["read"])] = float(row["theta"])
    # R0b: the laws equal E11's base factors
    r0b = 0.0
    with open(E11_RUN / "fpr.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["variant"] == "hermes1" and row["rule"] in ("band_direct", "band_ratio", "innorm_direct",
                                                                "innorm_ratio"):
                tl = float(row["t_rel"])
                if tl in t_grid:
                    r0b = max(r0b, abs(lw["base"][(row["rule"], row["read"])][t_grid.index(tl)] - float(row["base_factor"])))
    # R0c: program_block reproduces E9's build on E9's synthetic weights
    dev = MODELS[e14.model]
    rd, rr, ri, rin = streams(e9, e9.branch_cal, e14.m, e14.c, 0)
    ref = build(e9, dev, e14.g_min, e14.m, e14.c, rd, rin, 4)
    rd2 = streams(e9, e9.branch_cal, e14.m, e14.c, 0)[0]
    Wsyn = np.clip(rd2.normal(0.0, e9.w_sigma, (e9.R, e9.C)), -1.0, 1.0)
    mine = program_block(Wsyn, dev, e14.g_min, e14.m, e14.c, rd2, e9.g_ref)
    r0c = all(np.array_equal(ref[k_], mine[k_]) for k_ in ("gp", "gn", "nup", "nun", "gr", "nur"))

    res, scales, aqs = {}, {}, {}
    for net in NETWORKS:
        W, T, R = load_inputs(net)
        specs = layer_specs(W)
        M0 = {n: as_matrix(W[sp[0]]) for n, sp in specs.items()}
        cal_idx, ev_idx, _ = splits(e14, len(T["y"]))
        aq = dac_scales(W, M0, specs, T, R, cal_idx, e14)
        aqs[net] = aq
        blocks = choose_blocks(specs, e14)
        hw = output_sizes(W, M0, specs, T, R, cal_idx)
        pc = sample_positions(blocks, specs, hw, len(cal_idx), e14.n_cal, e14, 0)
        pe = sample_positions(blocks, specs, hw, len(ev_idx), e14.n_eval, e14, 1)
        t1 = time.perf_counter()
        Xc = block_inputs(W, M0, specs, T, R, cal_idx, blocks, pc, aq, e14)
        Xe = block_inputs(W, M0, specs, T, R, ev_idx, blocks, pe, aq, e14)
        t_inputs = time.perf_counter() - t1
        Wn = {}
        for n_ in {b[0] for b in blocks}:
            Wm = M0[n_].astype(np.float64)
            scales[(net, n_)] = mapping_scale(Wm)
            Wn[n_] = Wm / scales[(net, n_)]
        for bi, blk in enumerate(blocks):
            res[(net, bi)] = run_block(bi, blk, Wn[blk[0]], Xc[bi], Xe[bi], dev, t_grid, lw, theta_e11, e9, e14)
        if net == MAIN:                 # R2: blocks again from scratch
            r2 = True
            for bi in range(min(e14.r2_blocks, len(blocks))):
                Wm = M0[blocks[bi][0]].astype(np.float64)
                again = run_block(bi, blocks[bi], Wm / mapping_scale(Wm), Xc[bi], Xe[bi], dev, t_grid, lw,
                                  theta_e11, e9, e14)
                r2 &= all(np.array_equal(again[k_], res[(net, bi)][k_]) for k_ in ("fpr", "dec", "det"))
    out = {"blocks": blocks, "res": res, "scales": scales, "aq": aqs, "theta_e11": theta_e11,
           "base": {f"{k_[0]}|{k_[1]}": list(map(float, lw["base"][k_])) for k_ in lw["base"]
                    if k_[0] in ("band_direct", "band_ratio", "innorm_direct", "innorm_ratio")},
           "r0b": r0b, "r0c": bool(r0c), "r2": bool(r2), "t_laws": t_laws, "t_inputs": t_inputs,
           "seconds": time.perf_counter() - t0_, "specs": {n: list(sp[1:]) for n, sp in specs.items()}}
    return out


def worker(arg):
    job, e14, smoke, t_grid, run_dir = arg
    tag = "detection" if job == ("detection",) else "__".join(map(str, job))
    part = Path(run_dir) / "partial" / f"{tag}.done"
    if part.exists():
        return tag, "kept"
    if job == ("detection",):
        out = detection_job(e14, smoke, t_grid)
        tmp = Path(run_dir) / "records" / "detection.tmp.npz"
        flat = {}
        for (mp_, bi), r in out["res"].items():
            for k_, v_ in r.items():
                flat[f"{mp_}__{bi}__{k_}"] = np.asarray(v_)
        np.savez_compressed(tmp, **flat)
        tmp.replace(Path(run_dir) / "records" / "detection.npz")
        meta = {k_: v_ for k_, v_ in out.items() if k_ != "res"}
        meta["scales"] = {f"{a}|{b}": v for (a, b), v in out["scales"].items()}
        meta["theta_e11"] = {f"{a}|{b}": v for (a, b), v in out["theta_e11"].items()}
        (Path(run_dir) / "partial" / "detection.json").write_text(json.dumps(meta), encoding="utf-8")
    else:
        out = acc_job(job, e14, smoke)
        tmp = Path(run_dir) / "records" / f"{tag}.tmp.npz"
        np.savez_compressed(tmp, **out)
        tmp.replace(Path(run_dir) / "records" / f"{tag}.npz")
    part.write_text("done\n", encoding="utf-8")
    return tag, "done"


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables(run_dir, e14, t_grid, jobs, log):
    meta = json.loads((run_dir / "partial" / "detection.json").read_text(encoding="utf-8"))
    Z = np.load(run_dir / "records" / "detection.npz")
    blocks = meta["blocks"]
    nb = len(blocks)
    idx = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 11])).integers(0, nb, (e14.n_boot, nb))
    rows_l, rows_b, rows_f, rows_d, rows_det = [], [], [], [], []
    specs = meta["specs"]
    names = list(specs)
    for net in NETWORKS:
        for n_ in names:
            rows_l.append({"network": net, "layer": n_, "kernel": specs[n_][0], "stride": specs[n_][1],
                           "rows": specs[n_][3], "cols": specs[n_][4], "dac_full_scale": meta["aq"][net][n_],
                           "weight_scale": meta["scales"].get(f"{net}|{n_}", "")})
    boots = {}
    for net in NETWORKS:
        g = lambda bi, k_: Z[f"{net}__{bi}__{k_}"]  # noqa: E731
        for bi, (n_, r0, c0, cb) in enumerate(blocks):
            th = g(bi, "theta")
            rows_b.append({"network": net, "block": bi, "layer": n_, "row0": r0, "col0": c0, "cols": cb,
                           "groups": int(g(bi, "K")), "nx_mean": float(g(bi, "nx_mean")),
                           "nx_cv": float(g(bi, "nx_cv")), "input_zero_share": float(g(bi, "x_zero")),
                           **{f"theta0_{trt}_{ro}": float(th[k][0]) for k, (trt, ro) in
                              enumerate([(a, b) for a in READS for b in READOUTS])},
                           **{f"theta_in_{trt}_{ro}": float(th[k][1]) for k, (trt, ro) in
                              enumerate([(a, b) for a in READS for b in READOUTS])}})
        den = np.array([float(g(bi, "n_eval")) * float(g(bi, "K")) for bi in range(nb)])
        dn = np.stack([g(bi, "dec_n") for bi in range(nb)]).astype(float)
        nev = np.array([float(g(bi, "n_eval")) for bi in range(nb)])
        FP = np.stack([g(bi, "fpr") for bi in range(nb)]).astype(float)
        DC = np.stack([g(bi, "dec") for bi in range(nb)]).astype(float)
        DT = np.stack([g(bi, "det") for bi in range(nb)]).astype(float)
        for ri_, (name, ro, kind) in enumerate(RULES):
            for ki, trt in enumerate(READS):
                for ti, t in enumerate(t_grid):
                    num = FP[:, ri_, ki, ti]
                    est, lo, hi, plo, phi, boot, jk = ratio_ci(num, den, idx, e14)
                    boots[(net, name, trt, ti)] = (est, boot, jk)
                    per = num / den
                    rows_f.append({"network": net, "rule": name, "readout": ro, "kind": kind, "read": trt,
                                   "t_rel": t, "fpr": est, "fpr_lo": lo, "fpr_hi": hi, "fpr_pct_lo": plo,
                                   "fpr_pct_hi": phi, "block_p50": float(np.median(per)),
                                   "block_p90": float(np.quantile(per, 0.9)), "block_max": float(per.max()),
                                   "blocks_above_budget": int((per > e14.fpr_budget_ucb).sum())})
                    dr = {"network": net, "rule": name, "read": trt, "t_rel": t}
                    for d in range(e14.n_deciles):
                        dr[f"d{d + 1}"] = float(DC[:, ri_, ki, ti, d].sum() / dn[:, d].sum())
                    est_s, lo_s, hi_s, *_ = ratio_ci(DC[:, ri_, ki, ti, -1], dn[:, -1], idx, e14)
                    est_b, lo_b, hi_b, *_ = ratio_ci(DC[:, ri_, ki, ti, 0], dn[:, 0], idx, e14)
                    dr.update({"top_lo": lo_s, "top_hi": hi_s, "bottom_lo": lo_b, "bottom_hi": hi_b})
                    boots[(net, name, trt, ti, "dec")] = (
                        est_s - est_b,
                        DC[idx, ri_, ki, ti, -1].sum(axis=1) / dn[idx, -1].sum(axis=1)
                        - DC[idx, ri_, ki, ti, 0].sum(axis=1) / dn[idx, 0].sum(axis=1),
                        (DC[:, ri_, ki, ti, -1].sum() - DC[:, ri_, ki, ti, -1]) / (dn[:, -1].sum() - dn[:, -1])
                        - (DC[:, ri_, ki, ti, 0].sum() - DC[:, ri_, ki, ti, 0]) / (dn[:, 0].sum() - dn[:, 0]))
                    rows_d.append(dr)
                    for fi, f_ in enumerate(DET_FAULTS):
                        p1 = DT[:, fi, ri_, ki, ti] / nev
                        e_, lo_, hi_, *_ = ratio_ci(DT[:, fi, ri_, ki, ti], nev, idx, e14)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            x90 = np.log(0.1) / np.log(1.0 - p1)
                        n90 = np.where(p1 >= 1.0, 1.0, np.where(p1 > 0.0, np.ceil(x90 - 1e-9), np.inf))
                        rows_det.append({"network": net, "fault": f_, "rule": name, "read": trt, "t_rel": t,
                                         "p1": e_, "p1_lo": lo_, "p1_hi": hi_, "block_p1_p50": float(np.median(p1)),
                                         "n90_p50": float(np.median(n90)),
                                         "blocks_p1_below_2fpr0": int((p1 <= 2 * e14.fpr0).sum()),
                                         "blocks": nb})
    # accuracy
    T = dict(np.load(DATA / "test_set.npz"))
    _, _, acc_idx = splits(e14, len(T["y"]))
    y = T["y"][acc_idx]
    rows_a, rows_ac = [], []
    Ds = {}
    for net in NETWORKS:
        Ds[net] = D = np.load(run_dir / "records" / f"digital__{net}.npz")
        for k_ in ("float", "float_dac"):
            rows_a.append({"network": net, "variant": f"digital_{k_}", "seed": "", "t_rel": "",
                           "correct": int((D[k_] == y).sum()), "images": len(y), "accuracy": float((D[k_] == y).mean())})
    n_img = len(y)
    idx_i = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 13])).integers(0, n_img, (e14.n_boot, n_img))
    corr = {}
    for job in jobs:
        if job[0] in ("detection", "digital"):
            continue
        net, seed = job
        A = np.load(run_dir / "records" / f"{net}__{seed}.npz")
        for k_ in A.files:
            if "__" not in k_:
                continue
            v, ti = k_.split("__")
            c_ = (A[k_] == y)
            corr[(net, v, seed, int(ti))] = c_
            rows_a.append({"network": net, "variant": v, "seed": seed, "t_rel": e14.acc_t[int(ti)],
                           "correct": int(c_.sum()), "images": n_img, "accuracy": float(c_.mean())})
    acc_boot = {}
    for net in NETWORKS:
        seeds = sorted({k_[2] for k_ in corr if k_[0] == net})
        base_dac = Ds[net]["float_dac"] == y
        for ti, t in enumerate(e14.acc_t):
            pairs = [("noise", "digital_dac")] + ([(f_, "noise") for f_ in ACC_FAULTS] if net == MAIN else [])
            for a_, b_ in pairs:
                diff = np.mean([corr[(net, a_, s, ti)].astype(float) -
                                (base_dac if b_ == "digital_dac" else corr[(net, b_, s, ti)]).astype(float)
                                for s in seeds], axis=0)
                est = float(diff.mean())
                boot = diff[idx_i].mean(axis=1)
                jk = (diff.sum() - diff) / (n_img - 1)
                lo, hi = bca_interval(boot, est, [jk], e14.level)
                acc_boot[(net, a_, b_, ti)] = (est, boot, jk)
                rows_ac.append({"network": net, "variant": a_, "against": b_, "t_rel": t, "seeds": len(seeds),
                                "diff": est, "diff_lo": lo, "diff_hi": hi,
                                "images_changed": int(np.sum(np.abs(diff) > 0))})
    # primary claims
    tl = len(t_grid) - 1
    prim = []

    def add(pid, what, est, boot, jk):
        lo, hi = bca_interval(boot, est, [jk], e14.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": bca_p(boot, est, [jk])})

    for pid, rule in (("P1", "band_direct"), ("P2", "bandw_direct")):
        a = boots[(MAIN, rule, "per_time", tl)]
        b = boots[(MAIN, rule, "per_time", 0)]
        add(pid, f"{rule} per_time: fpr(last t) - fpr(t0)", a[0] - b[0], a[1] - b[1], a[2] - b[2])
    a = boots[(MAIN, "innorm_direct", "per_time", 0)]
    add("P3", "innorm_direct (E11 theta0) per_time: fpr(t0) - fpr0", a[0] - e14.fpr0, a[1] - e14.fpr0,
        a[2] - e14.fpr0)
    a = boots[(MAIN, "band_direct", "per_time", tl, "dec")]
    b = boots[(MAIN, "innormcal_direct", "per_time", tl, "dec")]
    add("P4", "top - bottom input-norm decile at last t, per_time: band_direct minus innormcal_direct",
        a[0] - b[0], a[1] - b[1], a[2] - b[2])
    ta = len(e14.acc_t) - 1
    for pid, a_, b_ in (("P5", "data_device_stuck", "noise"), ("P6", "data_column_open", "noise"),
                        ("P7", "noise", "digital_dac")):
        e_, bt, jk = acc_boot[(MAIN, a_, b_, ta)]
        add(pid, f"accuracy at t/t0 {e14.acc_t[ta]:g}: {a_} - {b_}", e_, bt, jk)
    adj = holm(np.array([p_["p"] for p_ in prim]))
    for p_, a_ in zip(prim, adj):
        p_["p_holm"] = float(a_)
    for fn, rows in (("layers.csv", rows_l), ("blocks.csv", rows_b), ("fpr.csv", rows_f), ("deciles.csv", rows_d),
                     ("detection.csv", rows_det), ("accuracy.csv", rows_a), ("acc_contrasts.csv", rows_ac),
                     ("primary.csv", prim)):
        write_csv(run_dir / fn, rows)
    return meta, Ds, rows_f, prim


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E14")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()

    e14 = E14Config()
    e9 = E9Config()
    dev = MODELS[e14.model]
    t_grid = list(t_grid_of(dev, e9))
    if args.smoke:
        t_grid = [1.0, 1e2, 1e6]
        e14 = dataclasses.replace(e14, n_cal_img=60, n_eval_img=60, n_acc_img=200, n_cal=300, n_eval=300,
                                  blocks_per_layer=1, acc_seeds=(0,), acc_t=(1.0, 1e6), n_boot=200, r2_blocks=1)
    jobs = [("detection",)] + [("digital", n) for n in NETWORKS] + [(n, s) for n in NETWORKS for s in e14.acc_seeds]
    jobs.sort(key=lambda j: 0 if j[0] == MAIN else (1 if j[0] == "digital" else 2))   # longest first
    inputs = [ROOT / "experiments" / n for n in (
        "E14/E14_workload.py", "E14/E14_config.py", "E14/E14_protocol.md", "E14/independent/e14_check.py",
        "E14/training/E14_train_resnet18.py", "E14/training/E14_finetune_hwa.py", "E11/E11_false_alarm_control.py",
        "E11/E11_config.py", "E10/E10_detection_bound.py",
        "E10/E10_config.py", "E9/E9_measured_statistics.py", "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py",
        "E3.1/E3_1_config.py",
        "E3/E3_config.py", "E1/E1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")] + \
        [E11_RUN / "calibration.csv", E11_RUN / "fpr.csv"]
    h0 = file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    data_ok = {n: hashlib.sha256((DATA / n).read_bytes()).hexdigest() == s if (DATA / n).exists() else False
               for n, s in INPUT_SHA256.items()}
    scripts_ok = [n for n, s_ in SCRIPT_SHA256.items() if h0.get(f"experiments/E14/{n}") != s_]
    if args.smoke:                       # the smoke run checks the pipeline, not the frozen files
        data_ok = {n: (DATA / n).exists() for n in INPUT_SHA256}
    if (missing and not args.smoke) or not all(data_ok.values()) or scripts_ok:
        print("E14: inputs missing or changed: " + ", ".join(missing + [n for n, ok in data_ok.items() if not ok]
                                                              + scripts_ok), file=sys.stderr)
        return 1
    plan = {"e14": json.loads(json.dumps(dataclasses.asdict(e14))), "t_grid": t_grid, "jobs": jobs,
            "rules": json.loads(json.dumps(RULES)), "det_faults": list(DET_FAULTS), "acc_faults": list(ACC_FAULTS),
            "networks": json.loads(json.dumps(NETWORKS)), "main": MAIN, "data_sha256": INPUT_SHA256,
            "smoke": args.smoke}
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        log = io_utils.get_logger("E14", ROOT / "logs" / "E14" / f"E14_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != json.loads(json.dumps(plan)) or prev["input_sha256"] != h0:
            log.info("E14 run %s: resume refused; plan or inputs differ from config.json", runstamp)
            return 1
        log.info("E14 run %s resumed", runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp="E14", suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger("E14", paths.logs / f"E14_{runstamp}.log")
        log.info("E14 run %s starting (smoke=%s, %d jobs, %d rules, %d time points)", runstamp, args.smoke,
                 len(jobs), len(RULES), len(t_grid))
        snap = io_utils.config_snapshot(e14, vars(args), {"runstamp": runstamp, "plan": plan,
                                                          "pcm_drift_version": pcm_drift.__version__,
                                                          "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t_start = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "records").mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(e14.workers, maxtasksperchild=1) as pool:
        for tag, st in pool.imap_unordered(worker, [(j, e14, args.smoke, t_grid, str(run_dir)) for j in jobs]):
            log.info("job %s %s (%.0f s)", tag, st, time.perf_counter() - t_start)
    meta, Ds, rows_f, prim = tables(run_dir, e14, t_grid, jobs, log)
    T = np.load(DATA / "test_set.npz")
    for net, D in Ds.items():
        log.info("R0a %s: reference logits, largest relative difference %.2e, argmax equal %d of %d", net,
                 float(D["ref_logit_rel"]), int(D["ref_argmax_equal"]), 256)
        if "float_all" in D.files:
            log.info("R0d %s: float accuracy on all %d test images %.4f (training log %s)", net, len(T["y"]),
                     float((D["float_all"] == T["y"]).mean()), NETWORKS[net][2])
    log.info("R0b: largest difference to E11's base factors %.3g", meta["r0b"])
    log.info("R0c: program_block equals E9's build: %s", meta["r0c"])
    log.info("R2: %d blocks recomputed, counts equal: %s", min(e14.r2_blocks, len(meta["blocks"])), meta["r2"])
    log.info("laws %.1f s, block inputs %.1f s, detection job %.0f s", meta["t_laws"], meta["t_inputs"],
             meta["seconds"])
    for r in rows_f:
        if r["network"] == MAIN and r["read"] == "per_time" and r["rule"] in ("band_direct", "innormcal_direct",
                                                                                  "innorm_direct", "const_t0_direct"):
            log.info("fpr %s %s t/t0 %g: %.4f (%.4f to %.4f), blocks above budget %d", r["network"], r["rule"],
                     r["t_rel"], r["fpr"], r["fpr_lo"], r["fpr_hi"], r["blocks_above_budget"])
    for p_ in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p_["id"], p_["claim"], p_["estimate"], p_["lo"],
                 p_["hi"], p_["p"], p_["p_holm"])
    log.info("E14 run %s finished (%.0f s)", runstamp, time.perf_counter() - t_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
