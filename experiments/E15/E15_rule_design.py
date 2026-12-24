#!/usr/bin/env python3
"""E15: offset estimate, scale over the age and decision of a check on the checksum residual, on
blocks and images of the trained network that the earlier experiments did not use, and on a second
network.

At a renewal (at t0, and at half of every later age, the oldest renewal in use when the age has
doubled) the checker reads its probes and measures the spread of its statistic on a few test
inferences. Each occasion (probe, test, use) finds the read noise in a state of its own, constant
over the occasion ("state"), or new in every inference ("white").

Run from the project root:

    python experiments/E15/E15_rule_design.py              (full run)
    python experiments/E15/E15_rule_design.py --smoke      (pipeline check)
    python experiments/E15/E15_rule_design.py --resume results/E15/<runstamp>

Outputs per run: results/E15/<runstamp>/{config.json, limits.csv, fpr.csv, detection.csv, spread.csv,
groups.csv, cost.csv, primary.csv, records/<set>_<b>.npz}, logs/E15/E15_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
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
from E3_1_backtest_scale import LIB_MODULES, bca_interval  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E10_detection_bound import var_parts  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import bca_p, build_laws  # noqa: E402
from E14_config import E14Config, INPUT_SHA256  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E15_config import FAULTS, MAIN, OFFSETS, READS, RULES, SETS, E15Config  # noqa: E402

EXP = "E15"
DATA = ROOT / "data" / "E14"
NAMES = [r[0] for r in RULES]


# ---------------------------------------------------------------------------
# blocks and inputs
# ---------------------------------------------------------------------------

def other_blocks(specs, e14, seed):
    """Up to four tiles per layer that E14 did not pick; E14's own tiles in the layers without others."""
    used = {b[:3] for b in net14.choose_blocks(specs, e14)}
    out = []
    for li, n in enumerate(net14.detection_layers(specs, e14)):
        rows, cols = specs[n][4], specs[n][5]
        cb = min(e14.tile, cols)
        tiles = [(r * e14.tile, c * cb) for r in range(rows // e14.tile) for c in range(cols // cb)]
        free = [t for t in tiles if (n,) + t not in used] or tiles
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2, li]))
        pick = rng.choice(len(free), size=min(e14.blocks_per_layer, len(free)), replace=False)
        out += [(n, free[i][0], free[i][1], cb) for i in sorted(pick)]
    return out


def prepare(si, e, e14):
    """Blocks, weights and DAC codes of the inputs of one set of arrays: per draw the inferences for
    learning and test (single positions) and the calibration and evaluation runs."""
    name, network, tiles, images, draws = SETS[si]
    W, T, R = net14.load_inputs(network)
    specs = net14.layer_specs(W)
    M0 = {n: net14.as_matrix(W[sp[0]]) for n, sp in specs.items()}
    cal14, ev14, _ = net14.splits(e14, len(T["y"]))
    perm = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 1])).permutation(len(T["y"]))
    cal, ev = (cal14, ev14) if images == "e14" else \
        (perm[e.first_image:e.first_image + e.n_images], perm[e.first_image + e.n_images:e.first_image + 2 * e.n_images])
    aq = net14.dac_scales(W, M0, specs, T, R, cal14, e14)
    blocks = net14.choose_blocks(specs, e14) if tiles == "e14" else other_blocks(specs, e14, e.seed_base)
    hw = net14.output_sizes(W, M0, specs, T, R, cal14)
    out = {}
    n_one = e.n_learn + e.n_test
    for k_, part, idx, plan in ((4, "Xl", cal, (n_one, 1)), (6, "Xc", cal, e.cal_runs), (7, "Xe", ev, e.eval_runs)):
        pos = [e141.runs(np.random.SeedSequence([e.seed_base, k_, si, bi]), draws, plan, len(idx), *hw[b[0]])
               for bi, b in enumerate(blocks)]
        X = net14.block_inputs(W, M0, specs, T, R, idx, blocks, pos, aq, e14)
        for bi, x in enumerate(X):
            out[f"{part}{bi}"] = x.reshape(draws, plan[0] * plan[1], -1)
    for bi, (n_, r0, c0, cb) in enumerate(blocks):
        Wm = M0[n_].astype(np.float64)
        out[f"W{bi}"] = (Wm / net14.mapping_scale(Wm))[r0:r0 + 128, c0:c0 + cb]
    n_tiles = {n: (sp[4] // 128) * max(1, sp[5] // 128) for n, sp in specs.items()}
    return out, {"blocks": blocks, "tiles_of_layer": [n_tiles[b[0]] for b in blocks]}


# ---------------------------------------------------------------------------
# one array
# ---------------------------------------------------------------------------

class Array:
    """A programmed array with its converters, probes and digital row sums."""

    def __init__(self, Wb, X_learn, dev, e, e14, e9, seq):
        self.dev, self.e, self.m, self.lam, self.g_min = dev, e, e14.m, e14.c / e14.m, e14.g_min
        rd, *self.rngs = [np.random.default_rng(s) for s in seq.spawn(1 + len(READS))]    # devices, one per read treatment
        self.rng = self.rngs[0]
        self.arr = net14.program_block(Wb, dev, e14.g_min, e14.m, e14.c, rd, e9.g_ref)
        R, C = Wb.shape
        self.R, self.C, self.K = R, C, C // e14.m
        self.U = np.clip(self.lam * Wb.reshape(R, self.K, self.m).sum(axis=2), -1.0, 1.0) * (1.0 - e14.g_min)
        T_ = np.concatenate([Wb * (1.0 - e14.g_min), self.U], axis=1)       # outputs of the targets
        self.q = e.fs_margin * float(np.abs(X_learn @ T_).max()) / 2 ** (e.adc_bits_data - 1)
        self.stp = 2.0 ** (e.adc_bits_data - e.adc_bits_ck)
        fs = self.q * 2 ** (e.adc_bits_data - 1)

        def codes_of(v):
            v = v / v.max()
            v = v * min(1.0, e.probe_range * fs / max(float(np.abs(v @ T_).max()), 1e-12))
            return np.rint(255.0 * v) / 255.0

        self.p = codes_of(X_learn.mean(axis=0))
        self.V = np.linalg.svd(X_learn, full_matrices=False)[2][:e.directions].T
        self.parts = []                                                       # (direction, sign, input)
        for k in range(self.V.shape[1]):
            for sg in (1.0, -1.0):
                v = np.maximum(sg * self.V[:, k], 0.0)
                if v.max() > 1e-9:
                    vq = codes_of(v)
                    self.parts.append((k, sg * float(v @ v) / float(vq @ v), vq))
        self.kappa0 = float(np.abs(self.p @ T_[:, :C]).sum())

    def read(self, t):
        """Read state of the array at age t, as E14.1's functions take it."""
        dev, a = self.dev, self.arr
        Gp, Gn = dev.drifted(a["gp"], a["nup"], t), dev.drifted(a["gn"], a["nun"], t)
        ep, en = self.rng.standard_normal((2,) + Gp.shape)
        F = float(dev.read_factor(t))
        return {"Gp": Gp, "Gn": Gn, "Rp": dev.read(a["gp"], Gp, t, ep), "Rn": dev.read(a["gn"], Gn, t, en),
                "vp": (np.abs(Gp) * dev.q_read(a["gp"]) * F) ** 2, "vn": (np.abs(Gn) * dev.q_read(a["gn"]) * F) ** 2}

    def noise(self, n, white):
        return self.rng.standard_normal((n, self.C + self.K)) if white else None

    def convert(self, X, S, white, z):
        y = e141.analog(X, X * X if white else None, S["Rp"] - S["Rn"], S["Gp"] - S["Gn"], S["vp"] + S["vn"],
                        "per_inference" if white else "per_time", z, 1.0)
        return e141.codes(y[:, :self.C], self.q, self.e.adc_bits_data), \
            e141.codes(y[:, self.C:], self.q * self.stp, self.e.adc_bits_ck)

    def sums(self, cd):
        """lambda q sum_j code_j of every group."""
        return self.lam * self.q * cd.reshape(len(cd), self.K, self.m).sum(axis=2)

    def healthy(self, X, S, white):
        """Checksum outputs, group sums (n x K) and codes."""
        z = self.noise(len(X), white)
        cd, ck = self.convert(X, S, white, z)
        return ck * (self.q * self.stp), self.sums(cd), cd, ck, z

    def faulty(self, X, S, white, z, cd, ck, fp):
        """Checksum output and group sum of the faulty group per fault (n x faults), and whether a
        code changed."""
        g, m, C = fp["g"], self.m, self.C
        cg, kg = cd[:, g * m:(g + 1) * m], ck[:, g]
        out_c, out_s = np.empty((len(X), len(FAULTS))), np.empty((len(X), len(FAULTS)))
        act = np.zeros((len(X), len(FAULTS)), bool)
        XX = X * X if white else None
        for fi, name in enumerate(FAULTS):
            dck, dsum = np.zeros(len(X), np.int64), np.zeros(len(X), np.int64)
            if name.startswith("adc_"):
                b, v = map(int, name.split("_")[1:])
                d = e141.stuck_code(cg[:, fp["j1"]], b, v) - cg[:, fp["j1"]]
                dsum, act[:, fi] = d, d != 0
            else:
                for j, (rd_, off_, var_) in e141.faulty_columns(name, S, self.arr["gt_p"], fp, C, m, self.g_min).items():
                    a = g * m + j if j < m else C + g
                    y = e141.analog(X, XX, rd_, off_, var_, "per_inference" if white else "per_time",
                                    None if z is None else z[:, a], 1.0)
                    if j < m:
                        d = e141.codes(y, self.q, self.e.adc_bits_data) - cg[:, j]
                        dsum = dsum + d
                    else:
                        d = e141.codes(y, self.q * self.stp, self.e.adc_bits_ck) - kg
                        dck = dck + d
                    act[:, fi] |= d != 0
            out_c[:, fi] = (kg + dck) * (self.q * self.stp)
            out_s[:, fi] = self.lam * self.q * (cg.sum(axis=1) + dsum)
        return out_c, out_s, act

    def probe(self, v, S, white):
        n = self.e.probe_reads if white else 1
        c, s, cd, _, _ = self.healthy(np.repeat(v[None], n, axis=0), S, white)
        return c.mean(axis=0), s.mean(axis=0), cd.mean(axis=0) * self.q

    def renew(self, t, X_learn, X_test, white):
        """Everything the checker keeps from a renewal at age t: probe residuals, row coefficients,
        drift compensation of the digital checksum, spread of every statistic."""
        S = self.read(t)
        c, s, y = self.probe(self.p, S, white)
        k = {"P": c - s, "kappa": self.kappa0 / float(np.abs(y).sum())}
        k["Pd"] = self.p @ self.U - k["kappa"] * s
        k["Q"] = np.zeros((self.V.shape[1], self.K))
        for d, w, v in self.parts:
            c_, s_, _ = self.probe(v, S, white)
            k["Q"][d] += w * (c_ - s_)
        c, s, *_ = self.healthy(X_learn, S, white)
        A = X_learn.T @ X_learn
        k["D"] = np.linalg.solve(A + self.e.ridge * np.trace(A) / self.R * np.eye(self.R), X_learn.T @ (c - s))
        St = self.read(t)                                                     # the test inferences: a state of their own
        c, s, *_ = self.healthy(X_test, St, white)
        k["s"] = np.sqrt((self.statistics(X_test, c, s, k, slice(None)) ** 2).mean(axis=(1, 2)))
        return k

    def statistics(self, X, c, s, k, g):
        """The residual after every offset estimate (offsets x n x columns); g selects the group."""
        r, a = c - s, (X.sum(axis=1) / self.p.sum())[:, None]
        rd = (X @ self.U)[:, g].reshape(len(X), -1) - k["kappa"] * s
        pick = lambda M: M[..., g].reshape(M.shape[:-1] + (-1,))  # noqa: E731
        return np.stack([r, r - a * pick(k["P"]), r - (X @ self.V) @ pick(k["Q"]), r - X @ pick(k["D"]), rd,
                         rd - a * pick(k["Pd"])])


def fault_plan(si, bi, d, R, K, m, e):
    rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 3, si, bi, d]))
    g, i1, j1 = int(rng.integers(K)), int(rng.integers(R)), int(rng.integers(m))
    cells = rng.choice(R * m, size=8, replace=False)
    return {"g": g, "i1": i1, "j1": j1, "i8": cells // m, "j8": cells % m, "pol": (bi + d) % 2}


def law_scale(Wb, X_cal, p, q, e, e14, e9, prep, dev, seq):
    """rho(t) of the residual and of the probe-corrected residual from the device model, as in E14.1:
    E11's per-value tables on the block's weights and inputs, the rounding term, and for the probe the
    spread of the difference between a probe at half the age and one read state later."""
    m, lam = e14.m, e14.c / e14.m
    R, C = Wb.shape
    K = C // m
    lv, w3 = prep["law_v"], Wb.reshape(R, K, m)
    U = np.clip(lam * w3.sum(axis=2), -1.0, 1.0)
    dP = np.zeros((len(e.t), e.design_draws, K))
    for d in range(e.design_draws):
        rd, rr = [np.random.default_rng(s) for s in np.random.SeedSequence([*seq, d]).spawn(2)]
        arr = net14.program_block(Wb, dev, e14.g_min, m, e14.c, rd, e9.g_ref)

        def residual(t):
            Gp, Gn = dev.drifted(arr["gp"], arr["nup"], t), dev.drifted(arr["gn"], arr["nun"], t)
            ep, en = rr.standard_normal((2,) + Gp.shape)
            y = p @ (dev.read(arr["gp"], Gp, t, ep) - dev.read(arr["gn"], Gn, t, en))
            return y[C:] - lam * y[:C].reshape(K, m).sum(axis=1)

        for ti, t in enumerate(e.t):
            dP[ti, d] = residual(t) - residual(max(t / 2.0, 1.0))
    var_d = (dP ** 2).mean(axis=(1, 2))
    a = X_cal.sum(axis=1) / p.sum()
    stp = 2.0 ** (e.adc_bits_data - e.adc_bits_ck)
    out = np.zeros((2, len(e.t)))
    for ti in range(len(e.t)):
        h, ve = prep["law_h"][ti], prep["law_ve"][ti]
        mu = np.interp(U, lv, h) - lam * np.interp(w3, lv, h).sum(axis=2)
        va = var_parts(ve, lv, w3, U, lam, 1, False)
        for i, Z in enumerate((X_cal, X_cal - a[:, None] * p[None])):
            a2 = float((a ** 2).mean()) * i
            out[i, ti] = float(((Z @ mu) ** 2).mean() + ((Z * Z) @ va).mean()) + a2 * var_d[ti] \
                + q ** 2 * (stp ** 2 + lam ** 2 * m) / 12.0 * (1.0 + a2)
    return np.sqrt(out / out[:, :1])


# ---------------------------------------------------------------------------
# limits
# ---------------------------------------------------------------------------

def window_mr(z, w):
    """Per window and column: the largest magnitude of the running sum, and the sum of squares, over w."""
    z = z.reshape((z.shape[0] // w, w) + z.shape[1:])
    return np.abs(np.cumsum(z, axis=1)).max(axis=1) / w, (z * z).sum(axis=1) / w


def cusum_limit(z, e, c=None):
    """Smallest h of a geometric and then a linear grid at which the pooled alarm rate over the
    columns of z is at most the nominal rate, by bisection (the rate falls with h)."""
    M = z.shape[1]
    cc = None if c is None else np.full(M, c)

    def first(g):
        lo, hi = 0, len(g) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            ok = e141.cusum_alarms(z, e.cusum_k, np.full(M, g[mid]), cc).mean() <= e.fpr0
            lo, hi = (lo, mid) if ok else (mid, hi)
        return lo, hi

    g = np.geomspace(*e.h_grid)
    lo, hi = first(g)
    f = np.linspace(g[lo], g[hi], e.h_fine)
    return float(f[first(f)[1]])


def limits_of(z, e):
    """Limits at the nominal rate from calibration streams z (inferences x columns): band, CUSUM
    alone, band at half the rate with its CUSUM, running sum and sum of squares of a window."""
    th, c = e141.upper_quantile(z, 1.0 - e.fpr0), e141.upper_quantile(z, 1.0 - e.fpr0 / 2.0)
    a, b = window_mr(z, e.window)
    return np.array([th, cusum_limit(z, e), c, cusum_limit(z, e, c), np.quantile(a, 1.0 - e.alpha_window / 2.0),
                     np.quantile(b, 1.0 - e.alpha_window / 2.0)])


def decide(z, kind, lim, e):
    """Per window of an evaluation stream: the number of alarms, or for mr the larger of the running
    sum and the root of the sum of squares over their limits."""
    if kind == "mr":
        a, b = window_mr(z, e.window)
        return np.maximum(a / lim[4], np.sqrt(b / lim[5])).astype(np.float32)
    M = z.shape[1]
    if kind == "band":
        al = np.abs(z) > lim[0]
    elif kind == "cusum":
        al = e141.cusum_alarms(z, e.cusum_k, np.full(M, lim[1]))
    else:
        al = e141.cusum_alarms(z, e.cusum_k, np.full(M, lim[3]), np.full(M, lim[2]))
    return al.reshape(-1, e.window, M).sum(axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def setup(si, bi, d, prep, e, e14, e9):
    X = {k_: prep[f"{k_}{bi}"][d] / 255.0 for k_ in ("Xl", "Xc", "Xe")}
    A = Array(prep[f"W{bi}"].astype(np.float64), X["Xl"][:e.n_learn], MODELS[e14.model], e, e14, e9,
              np.random.SeedSequence([e.seed_base, 1, si, bi, d]))
    return A, X["Xl"][:e.n_learn], X["Xl"][e.n_learn:], X["Xc"], X["Xe"]


def block_job(si, bi, prep, pool, e, e14, e9, cal_only=False):
    """Every draw of a block. cal_only: the calibration streams (reads x offsets x draws x n x K);
    otherwise the window decisions of the healthy groups and of the faulty group."""
    draws = min(SETS[si][4], e.max_draws)
    nT, nF, nO, w = len(e.t), len(FAULTS), len(OFFSETS), e.window
    cal, rec = [], None
    for d in range(draws):
        A, Xl, Xt, Xc, Xe = setup(si, bi, d, prep, e, e14, e9)
        fp = fault_plan(si, bi, d, A.R, A.K, A.m, e)
        nw = len(Xe) // w
        if rec is None:
            rec = {"healthy": np.zeros((len(READS), len(RULES), nT, draws, nw, A.K), np.float32),
                   "faulty": np.zeros((len(READS), len(RULES), nT, draws, nw, nF), np.float32),
                   "cal": np.zeros((len(READS), len(RULES), draws, len(Xc) // w, A.K), np.float32),
                   "limits": np.zeros((len(READS), nO, draws, 6)), "s": np.zeros((len(READS), nT, draws, nO)),
                   "rms": np.zeros((len(READS), nT, draws, nO)), "act": np.zeros((len(READS), nT, draws, nF)),
                   "clip": np.zeros((len(READS), nT, draws)), "rho": np.zeros((2, nT)), "group": np.zeros(draws, np.int32)}
        rec["group"][d] = fp["g"]
        if d == 0 and not cal_only:
            rec["rho"] = law_scale(prep[f"W{bi}"].astype(np.float64), Xc, A.p, A.q, e, e14, e9, prep, A.dev,
                                   (e.seed_base, 5, si, bi))
        for ki, trt in enumerate(READS):
            white, A.rng = trt == "white", A.rngs[ki]
            k0 = A.renew(1.0, Xl, Xt, white)
            c, s, *_ = A.healthy(Xc, A.read(1.0), white)
            zc = A.statistics(Xc, c, s, k0, slice(None)) / k0["s"][:, None, None]
            if cal_only:
                cal.append(zc.astype(np.float32))
                continue
            own = [limits_of(zc[o], e) if any(r[1] == OFFSETS[o] and r[4] == "array" for r in RULES) else np.full(6, np.nan)
                   for o in range(nO)]
            rec["limits"][ki, :, d] = own
            for ui, (_, o, _, kind, src) in enumerate(RULES):
                oi = OFFSETS.index(o)
                rec["cal"][ki, ui, d] = decide(zc[oi], kind, pool[ki, oi] if src == "pool" else own[oi], e)
            for ti, t in enumerate(e.t):
                kr = k0 if ti == 0 else A.renew(t / 2.0, Xl, Xt, white)
                S = A.read(t)
                c, s, cd, ck, z = A.healthy(Xe, S, white)
                fc, fs, act = A.faulty(Xe, S, white, z, cd, ck, fp)
                rec["act"][ki, ti, d] = act.mean(axis=0)
                rec["clip"][ki, ti, d] = float(((cd == -128) | (cd == 127)).mean())
                g = slice(fp["g"], fp["g"] + 1)
                u = np.concatenate([A.statistics(Xe, c, s, kr, slice(None)), A.statistics(Xe, fc, fs, kr, g)], axis=2)
                rec["s"][ki, ti, d], rec["rms"][ki, ti, d] = kr["s"], np.sqrt((u[:, :, :A.K] ** 2).mean(axis=(1, 2)))
                for ui, (_, o, sc, kind, src) in enumerate(RULES):
                    oi = OFFSETS.index(o)
                    scale = {"const": k0["s"][oi], "meas": kr["s"][oi], "law": k0["s"][oi] * rec["rho"][int(o == "p1"), ti]}[sc]
                    v = decide(u[oi] / scale, kind, pool[ki, oi] if src == "pool" else own[oi], e)
                    rec["healthy"][ki, ui, ti, d], rec["faulty"][ki, ui, ti, d] = v[:, :A.K], v[:, A.K:]
    if cal_only:
        cal = np.stack(cal)                                                   # draws * reads
        return cal.reshape((draws, len(READS)) + cal.shape[1:])
    return rec


def worker(arg):
    kind, si, bi, e, e14, run_dir = arg
    run_dir = Path(run_dir)
    part = run_dir / "partial" / f"{kind}_{SETS[si][0]}_{bi}.done"
    if part.exists():
        return part.stem, 0.0
    t0 = time.perf_counter()
    prep = np.load(run_dir / "partial" / f"prep_{SETS[si][0]}.npz")
    if kind == "cal":
        np.save(run_dir / "partial" / f"cal_{bi}.npy", block_job(si, bi, prep, None, e, e14, E9Config(), cal_only=True))
    else:
        L = np.load(run_dir / "records" / "limits.npz")
        np.savez_compressed(run_dir / "records" / f"{SETS[si][0]}_{bi}.npz",
                            **block_job(si, bi, prep, L["pool"], e, e14, E9Config()))
    part.write_text("done\n", encoding="utf-8")
    return part.stem, time.perf_counter() - t0


def pooled_limits(run_dir, nb, e):
    """One set of limits per read treatment and offset from every calibration stream of the
    development arrays."""
    Z = [np.load(run_dir / "partial" / f"cal_{b}.npy") for b in range(nb)]      # draws x reads x offsets x n x K
    pool = np.zeros((len(READS), len(OFFSETS), 6))
    for ki, oi in np.ndindex(len(READS), len(OFFSETS)):
        z = np.concatenate([np.moveaxis(a[:, ki, oi], 1, 0).reshape(a.shape[3], -1) for a in Z], axis=1).astype(np.float64)
        pool[ki, oi] = limits_of(z, e)
    return pool


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def as_codes(v, kind):
    """Window decisions as integers: alarm counts, or for mr the statistic in steps of a hundredth of
    its limit."""
    return v.astype(np.int64) if kind != "mr" else np.minimum(np.floor(v.astype(np.float64) * 100.0), 1000).astype(np.int64)


def hist(codes, n):
    """Histogram of every row of codes (blocks x values)."""
    return np.stack([np.bincount(c.ravel(), minlength=n)[:n] for c in codes]).astype(float)


def exact(H, alpha):
    """k and g for each row of H (replicates x codes): P(code >= k) + g P(code = k - 1) = alpha."""
    n = H.sum(axis=1, keepdims=True)
    tail = np.concatenate([np.cumsum(H[:, ::-1], axis=1)[:, ::-1], np.zeros((len(H), 1))], axis=1) / n
    k = np.argmax(tail <= alpha, axis=1)
    r = np.arange(len(H))
    below = np.where(k > 0, tail[r, np.maximum(k - 1, 0)] - tail[r, k], 1.0)
    return k, np.where(k > 0, (alpha - tail[r, k]) / np.maximum(below, 1e-300), 0.0)


def share(G, k, g):
    """Share of windows reported for each row of G (replicates x codes) at limits k, g."""
    n = G.sum(axis=1)
    tail = np.concatenate([np.cumsum(G[:, ::-1], axis=1)[:, ::-1], np.zeros((len(G), 1))], axis=1)
    r = np.arange(len(G))
    return (tail[r, k] + g * np.where(k > 0, G[r, np.maximum(k - 1, 0)], 0)) / n


class Boot:
    """Resampling of blocks as weights: row 0 the sample, then the replicates, then the jackknife."""

    def __init__(self, nb, e):
        idx = np.random.default_rng(np.random.SeedSequence([e.seed_base, 11, nb])).integers(0, nb, (e.n_boot, nb))
        w = np.stack([np.bincount(i, minlength=nb) for i in idx])
        self.W = np.concatenate([np.ones((1, nb)), w, 1 - np.eye(nb)])           # integers, exact in double precision
        self.B, self.level = e.n_boot, e.level

    def ci(self, v):
        """Estimate and BCa interval from the values of all rows of weights."""
        lo, hi = bca_interval(v[1:self.B + 1], float(v[0]), [v[self.B + 1:]], self.level)
        return float(v[0]), lo, hi

    def test(self, v):
        return bca_p(v[1:self.B + 1], float(v[0]), [v[self.B + 1:]])


def tables(run_dir, e, metas):
    """Every table of the run from the records."""
    w = e.window
    recs = {s[0]: [dict(np.load(run_dir / "records" / f"{s[0]}_{b}.npz")) for b in range(len(metas[s[0]]["blocks"]))]
            for s in SETS}
    lim = np.load(run_dir / "records" / "limits.npz")["pool"]
    write = net14.write_csv
    write(run_dir / "limits.csv", [{"read": READS[ki], "offset": OFFSETS[oi], **dict(zip(
        ("band", "cusum", "band_half", "cusum_half", "running_sum", "sum_of_squares"), map(float, lim[ki, oi])))}
        for ki, oi in np.ndindex(len(READS), len(OFFSETS))])
    rows_f, rows_d, rows_g, rows_a, keep = [], [], [], [], {}
    for sname, _, _, _, _ in SETS:
        Z = recs[sname]
        nb = len(Z)
        bt = Boot(nb, e)
        tw = np.array(metas[sname]["tiles_of_layer"], float)
        lay = [b[0] for b in metas[sname]["blocks"]]
        tw = tw / np.array([lay.count(n) for n in lay])
        for ki, ui in np.ndindex(len(READS), len(RULES)):
            rule, kind = NAMES[ui], RULES[ui][3]
            n = 1001 if kind == "mr" else w + 1
            cal = np.concatenate([as_codes(z["cal"][ki, ui], kind).ravel() for z in recs["dev"]])
            k0 = 100 if kind == "mr" else int(exact(np.bincount(cal, minlength=n)[None], e.alpha_window)[0][0])
            for ti, t in enumerate(e.t):
                C = [as_codes(z["healthy"][ki, ui, ti], kind) for z in Z]
                H = hist(C, n)
                HW = bt.W @ H
                base = {"set": sname, "read": READS[ki], "rule": rule, "t_rel": t}
                r = dict(base)
                if kind != "mr":
                    al = np.array([c.sum() for c in C], float), np.array([c.size * w for c in C], float)
                    f = bt.ci((bt.W @ al[0]) / (bt.W @ al[1]))
                    per = al[0] / al[1]
                    r.update({"fpr": f[0], "fpr_lo": f[1], "fpr_hi": f[2], "block_max": float(per.max())})
                else:
                    r.update({"fpr": "", "fpr_lo": "", "fpr_hi": "", "block_max": ""})
                held = share(HW, np.full(len(HW), k0), np.zeros(len(HW)))
                h_ = bt.ci(held)
                k, g = exact(HW, e.alpha_window)
                kp = bt.W[1:bt.B + 1] @ H
                qk = np.quantile(exact(kp, e.alpha_window)[0], [0.025, 0.975])
                r.update({"k_t0": k0, "window_rate": h_[0], "window_rate_lo": h_[1], "window_rate_hi": h_[2],
                          "window_rate_block_max": float((H[:, k0:].sum(axis=1) / H.sum(axis=1)).max()),
                          "k_matched": int(k[0]), "g_matched": float(g[0]), "k_matched_lo": float(qk[0]), "k_matched_hi": float(qk[1])})
                rows_f.append(r)
                keep[("held", sname, ki, rule, ti)] = held
                per_g = np.concatenate([c.sum(axis=1).ravel() / (c.shape[1] * w) for c in C]) if kind != "mr" else None
                if per_g is not None and sname != "dev":
                    rows_g.append({**base, "groups": per_g.size, "p50": float(np.median(per_g)), "p90": float(np.quantile(per_g, 0.9)),
                                   "p99": float(np.quantile(per_g, 0.99)), "largest": float(per_g.max()),
                                   "never": float((per_g == 0).mean()), "above_2_percent": float((per_g > 0.02).mean()),
                                   "above_10_percent": float((per_g > 0.1).mean())})
                F = [as_codes(z["faulty"][ki, ui, ti], kind) for z in Z]               # draws x windows x faults
                for fi, fault in enumerate(FAULTS):
                    G = bt.W @ hist([c[..., fi] for c in F], n)
                    pm, ph = share(G, k, g), share(G, np.full(len(G), k0), np.zeros(len(G)))
                    keep[("power", sname, ki, rule, ti, fault)], keep[("power_held", sname, ki, rule, ti, fault)] = pm, ph
                    a, b = bt.ci(pm), bt.ci(ph)
                    rows_d.append({**base, "fault": fault, "power": a[0], "power_lo": a[1], "power_hi": a[2],
                                   "power_t0_limits": b[0], "power_t0_limits_lo": b[1], "power_t0_limits_hi": b[2]})
                    if sname != "dev" and rule in SHOWN:
                        x = np.stack([(c[..., fi] >= k[0]).mean(axis=1) + g[0] * (c[..., fi] == k[0] - 1).mean(axis=1) for c in F])
                        q_ = np.quantile(x, [0.25, 0.5, 0.75])
                        rows_a.append({**base, "fault": fault, "arrays": x.size, "at_most_005": float((x <= 0.05).mean()),
                                       "at_least_095": float((x >= 0.95).mean()), "p25": float(q_[0]), "p50": float(q_[1]), "p75": float(q_[2]),
                                       "mean": float(x.mean()), "mean_by_tiles": float((x.mean(axis=1) * tw).sum() / tw.sum())})
    rows_s = []
    for sname, *_ in SETS:
        Z = recs[sname]
        for ki, ti, oi in np.ndindex(len(READS), len(e.t), len(OFFSETS)):
            rel = np.concatenate([z["rms"][ki, ti, :, oi] / z["rms"][ki, 0, :, 0] for z in Z])
            ratio = np.concatenate([z["rms"][ki, ti, :, oi] / z["s"][ki, ti, :, oi] for z in Z])
            rows_s.append({"set": sname, "read": READS[ki], "offset": OFFSETS[oi], "t_rel": e.t[ti],
                           "spread_over_residual_at_t0": float(np.median(rel)), "spread_over_measured": float(np.median(ratio)),
                           "spread_over_measured_p10": float(np.quantile(ratio, 0.1)), "spread_over_measured_p90": float(np.quantile(ratio, 0.9))})
    write(run_dir / "fpr.csv", rows_f)
    write(run_dir / "detection.csv", rows_d)
    write(run_dir / "groups.csv", rows_g)
    write(run_dir / "arrays.csv", rows_a)
    write(run_dir / "spread.csv", rows_s)
    write(run_dir / "cost.csv", cost_rows(e))
    prim = primary(keep, recs, e)
    write(run_dir / "primary.csv", prim)
    return {"fpr": rows_f, "detection": rows_d, "primary": prim,
            "clip": {s[0]: float(max(z["clip"].max() for z in recs[s[0]])) for s in SETS}}


SHOWN = ("none_const_mr", "none_meas_mr", MAIN, "p4_meas_mr", "rows_meas_mr", "p1_meas_comb")
HARM = ("data_line_open",) + tuple(f for f in FAULTS if f.startswith("adc_"))        # the nine faults of E14.1's accuracy runs


def cost_rows(e, R=128, C=128, m=16):
    """Digital work and storage of a tile (K groups) per offset estimate; the tile performs R C products."""
    K = C // m
    rows = []
    for o in OFFSETS:
        mac = {"none": 0, "p1": K, "p4": e.directions * (R + K), "rows": R * K, "dig": R * K, "dig_p1": (R + 1) * K}[o]
        coef = {"none": 0, "p1": K, "p4": e.directions * (R + K), "rows": R * K, "dig": R * K, "dig_p1": (R + 1) * K}[o]
        reads = {"none": 0, "p1": 1, "p4": 2 * e.directions, "rows": 0, "dig": 1, "dig_p1": 1}[o]
        rows.append({"offset": o, "products_per_inference": mac, "share_of_tile_products": mac / (R * C), "coefficients": coef,
                     "input_sum": int(o in ("p1", "dig_p1")), "probe_reads_per_renewal": reads,
                     "fault_free_inferences_per_renewal": e.n_test + (e.n_learn if o == "rows" else 0),
                     "checksum_columns": int(not o.startswith("dig")) * K})
    return rows


def primary(keep, recs, e):
    tp, ki = e.t.index(e.t_primary), 0
    bt = Boot(len(recs["held"]), e)
    pw = lambda rule, f, ti=tp: keep[("power", "held", ki, rule, ti, f)]  # noqa: E731
    held = lambda rule, ti: keep[("held", "held", ki, rule, ti)]  # noqa: E731
    nine = lambda rule: np.mean([pw(rule, f) for f in HARM], axis=0)  # noqa: E731
    at = f"t/t0 = {e.t_primary:g}"
    line, bit5 = "data_line_open", "adc_5_1"
    claims = [
        ("P1", f"windows of healthy groups reported with the limits of t0, {MAIN} - 0.01, {at}", held(MAIN, tp) - 0.01),
        ("P2", f"detection, data line open, {MAIN} - none_const_mr, {at}", pw(MAIN, line) - pw("none_const_mr", line)),
        ("P3", f"detection, bit 5 stuck at 1, {MAIN} - none_const_mr, {at}", pw(MAIN, bit5) - pw("none_const_mr", bit5)),
        ("P4", f"detection, mean of nine faults, {MAIN} - p1_const_mr (the scale), {at}", nine(MAIN) - nine("p1_const_mr")),
        ("P5", f"detection, mean of nine faults, {MAIN} - p1_meas_comb (the decision), {at}", nine(MAIN) - nine("p1_meas_comb")),
        ("P6", f"detection, mean of nine faults, rows_meas_mr - {MAIN}, {at}", nine("rows_meas_mr") - nine(MAIN)),
        ("P7", f"windows of healthy groups reported with the limits of t0, {MAIN} - p1_law_mr, {at}", held(MAIN, tp) - held("p1_law_mr", tp))]
    p = [bt.test(v) for _, _, v in claims]
    out = []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        est, lo, hi = bt.ci(v)
        out.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": p_, "p_holm": ph})
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E15")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e14, e9, e11 = E15Config(), E14Config(), E9Config(), E11Config()
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261249, t=(1.0, 1e4), eval_runs=(2, 1000), design_draws=4, n_boot=200, max_draws=2)
        e14 = dataclasses.replace(e14, blocks_per_layer=1)
        e9, e11 = dataclasses.replace(e9, law_rows=40_000), dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
    inputs = [ROOT / "experiments" / n for n in (
        "E15/E15_rule_design.py", "E15/E15_config.py", "E15/E15_protocol.md", "E15/independent/e15_check.py",
        "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py", "E14.1/independent/e141_check.py", "E14/E14_workload.py", "E14/E14_config.py",
        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E10/E10_detection_bound.py", "E10/E10_config.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py",
        "E3/E3_config.py", "E1/E1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = net14.file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    bad = [n for n, s in INPUT_SHA256.items()
           if not (DATA / n).exists() or hashlib.sha256((DATA / n).read_bytes()).hexdigest() != s]
    if (missing and not args.smoke) or bad:
        print("E15: inputs missing or changed: " + ", ".join(missing + bad), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e15": dataclasses.asdict(e), "e14": dataclasses.asdict(e14), "offsets": OFFSETS, "rules": RULES,
                                  "reads": READS, "faults": FAULTS, "sets": SETS, "main": MAIN, "smoke": args.smoke}))
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        log = io_utils.get_logger(EXP, ROOT / "logs" / EXP / f"{EXP}_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            log.info("%s run %s: resume refused; plan or inputs differ from config.json", EXP, runstamp)
            return 1
        log.info("%s run %s resumed", EXP, runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp=EXP, suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger(EXP, paths.logs / f"{EXP}_{runstamp}.log")
        log.info("%s run %s starting (smoke=%s, %d rules, %d faults, %d ages, sets %s)", EXP, runstamp, args.smoke,
                 len(RULES), len(FAULTS), len(e.t), ", ".join(s[0] for s in SETS))
        snap = io_utils.config_snapshot(e, vars(args), {"runstamp": runstamp, "plan": plan,
                                                        "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "records").mkdir(exist_ok=True)
    metas = {}
    laws = None
    for si, s in enumerate(SETS):
        pj = run_dir / "partial" / f"prep_{s[0]}.json"
        if not pj.exists():
            if laws is None:
                lw = build_laws(0, E11_VARIANTS[0], e9, e11, list(e.t))
                laws = {"law_v": lw["v"], "law_h": np.stack(lw["h"]), "law_ve": np.stack(lw["ve"])}
            arrs, meta = prepare(si, e, e14)
            np.savez(run_dir / "partial" / f"prep_{s[0]}.npz", **arrs, **laws)
            pj.write_text(json.dumps(meta), encoding="utf-8")
            log.info("inputs of set %s ready: %d blocks (%.0f s)", s[0], len(meta["blocks"]), time.perf_counter() - t0)
        metas[s[0]] = json.loads(pj.read_text(encoding="utf-8"))

    def go(jobs):
        with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
            for i, (tag, sec) in enumerate(pool.imap_unordered(worker, [(*j, e, e14, str(run_dir)) for j in jobs])):
                if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                    log.info("job %s done (%.0f s); %d of %d, %.0f s since the start", tag, sec, i + 1, len(jobs), time.perf_counter() - t0)

    if not (run_dir / "records" / "limits.npz").exists():
        nb = len(metas["dev"]["blocks"])
        go([("cal", 0, b) for b in range(nb)])
        np.savez_compressed(run_dir / "records" / "limits.npz", pool=pooled_limits(run_dir, nb, e))
        log.info("limits from the development arrays (%.0f s)", time.perf_counter() - t0)
    go([("ev", si, b) for si, s in enumerate(SETS) for b in range(len(metas[s[0]]["blocks"]))])
    out = tables(run_dir, e, metas)
    prep = np.load(run_dir / "partial" / "prep_held.npz")
    again = block_job(1, 0, prep, np.load(run_dir / "records" / "limits.npz")["pool"], e, e14, E9Config())
    old = np.load(run_dir / "records" / "held_0.npz")
    log.info("R2: block 0 of the held-out set computed again, every record equal: %s",
             all(np.array_equal(np.asarray(v), old[k_], equal_nan=True) for k_, v in again.items()))
    log.info("largest share of clipped codes in a healthy array: %s", ", ".join(f"{k_} {v:.2e}" for k_, v in out["clip"].items()))
    for r in out["fpr"]:
        if r["set"] == "held" and r["read"] == "state" and r["rule"] in SHOWN:
            log.info("%s t/t0 %g: windows reported %.4f (%.4f to %.4f)", r["rule"], r["t_rel"], r["window_rate"],
                     r["window_rate_lo"], r["window_rate_hi"])
    for p_ in out["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p_["id"], p_["claim"], p_["estimate"], p_["lo"], p_["hi"],
                 p_["p"], p_["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, runstamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
