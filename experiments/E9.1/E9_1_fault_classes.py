#!/usr/bin/env python3
"""E9.1: fault classes of the differential encoding under measurement-fitted statistics.

The band of E9 (theta0 from the calibration ensemble at t0, rho(t) from the
variance law, read noise drawn once per time point) is applied to persistent
faults in the evaluation arrays of E9: single data and checksum devices
(stuck low or high, at the farther level, a swapped pair, read-conductance
offsets), several devices of one group, rows, open bit lines of data and
checksum columns, broken word lines, input faults, faults of the column
readout and ADC (stuck bits, offset, gain, dead column; on a data column, on a
checksum column, on a readout shared by a group), abnormal drift of a device
or a row, faults of the ratio reference cell, and bridges of adjacent bit
lines or word lines. Every class is evaluated with the analog residual of E9
and with the residual of a digitized datapath (an ADC on every logical
column; band theta_z rho_dig(t) with the quantization term of Proposition 3).
One fault instance per evaluation array; its positions are shared by every
class.

Detection is the power of a count rule on a window of n inferences: alarm
when at least k*(n) inferences of the window raise an alarm in the groups the
fault changes (group level) or in any group (array level), with k*(n) set on
the fault-free counts of the same groups so that the window false-alarm rate
is at most alpha. Reported per configuration, readout, datapath, class and t:
the power for n in a grid, N90 (the smallest n with power 0.9), the mean
alarm rates with and without the fault, the excess and the attributable rate
with array bootstrap intervals, the first and the last t up to which the
fault is detected within a budget N*, and d_min of the band for data and
checksum devices.

The engine and the two array adapters (measured and provisional statistics)
are also used by E5.1.

Run from the project root:

    python experiments/E9.1/E9_1_fault_classes.py              (full run)
    python experiments/E9.1/E9_1_fault_classes.py --smoke      (pipeline check)
    python experiments/E9.1/E9_1_fault_classes.py --resume results/E9.1/<runstamp>

Outputs per run: results/E9.1/<runstamp>/{config.json, detection.csv,
keep.csv, dmin.csv, calibration.csv, fault_free.csv, audit.csv,
records/<configuration>.npz, partial/<configuration>.json},
logs/E9.1/E9.1_<runstamp>.log.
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
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import ndtri  # noqa: E402
from scipy.stats import binom  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import checksum, encodings, io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.drift_model import conductance_at  # noqa: E402
from pcm_drift.measured_model import MeasuredLaw  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_1_backtest_scale import build_array as build_array_prov  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E9_measured_statistics import build, group_defect, streams, t_grid_of  # noqa: E402
from E9_1_config import CONFIGS, SOFT_D, E91Config, class_list  # noqa: E402


# ---------------------------------------------------------------------------
# array adapters: per time point the read conductances of both polarities, the
# residuals exactly as the reference experiment forms them, and the ratio scale
# ---------------------------------------------------------------------------


class MeasuredArray:
    """One array of E9 (measured statistics), read once per time point in E9's draw order."""

    def __init__(self, conf, e9, branch, a, n_mvm):
        _, _, dname, g_min, m, c = conf
        self.dev, self.g_min, self.m, self.c = MODELS[dname], float(g_min), m, c
        self.e9 = e9
        R, C = e9.R, e9.C
        rd, rr, _ri, rin = streams(e9, branch, m, c, a)
        self.rr = rr
        self.arr = build(e9, self.dev, g_min, m, c, rd, rin, n_mvm)
        W = np.clip(streams(e9, branch, m, c, a)[0].normal(0.0, e9.w_sigma, (R, C)), -1.0, 1.0)
        U = np.clip((c / m) * W.reshape(R, C // m, m).sum(axis=2), -1.0, 1.0)
        V = np.concatenate([W, U], axis=1)
        self.tgt = (g_min + (1.0 - g_min) * np.maximum(V, 0.0), g_min + (1.0 - g_min) * np.maximum(-V, 0.0))
        self.X = self.arr["X"]
        self.g0_read = None

    def at(self, t):
        dev, arr, m, c, C = self.dev, self.arr, self.m, self.c, self.e9.C
        Gp = dev.drifted(arr["gp"], arr["nup"], t)
        Gn = dev.drifted(arr["gn"], arr["nun"], t)
        ep, en = self.rr.standard_normal((2,) + Gp.shape)
        Gp_rd = dev.read(arr["gp"], Gp, t, ep)
        Gn_rd = dev.read(arr["gn"], Gn, t, en)
        L = Gp_rd - Gn_rd
        r = self.X @ group_defect(L, m, c, C)
        Gr = dev.drifted(np.array(arr["gr"]), np.array(arr["nur"]), t)
        er = self.rr.standard_normal()
        gr_read = float(dev.read(np.array(arr["gr"]), Gr, t, er))
        if self.g0_read is None:
            self.g0_read = gr_read
        self.t, self.ep, self.en, self.er = t, ep, en, er
        self.Gp, self.Gn, self.L = Gp_rd, Gn_rd, L
        self.s = self.g0_read / gr_read
        return r, self.s

    def drift_G(self, pol, rows, cols, dnu):
        """Read conductances at the current t of devices whose drift exponent is nu + dnu (same read draw)."""
        gp = (self.arr["gp"] if pol == 0 else self.arr["gn"])[rows, cols]
        nu = (self.arr["nup"] if pol == 0 else self.arr["nun"])[rows, cols]
        e = (self.ep if pol == 0 else self.en)[rows, cols]
        G = gp if self.t <= 1.0 else gp * self.t ** (-(nu + dnu))
        return self.dev.read(gp, G, self.t, e)

    def ref_scale(self, kind, dnu=0.0):
        """Ratio scale at the current t with a faulty reference cell."""
        if kind == "stuck":
            return 1.0
        gr, nur = self.arr["gr"], self.arr["nur"]
        G = gr if self.t <= 1.0 else gr * self.t ** (-(nur + dnu))
        return self.g0_read / float(self.dev.read(np.array(gr), np.array(G), self.t, self.er))


class ProvisionalArray:
    """One array of E3.1 (provisional statistics, differential encoding), as E3.1 builds and reads it."""

    def __init__(self, conf, cfg, e3, e31, branch_dev, branch_in, a, n_mvm):
        _, _, enc, sig, m, c = conf
        self.cfg, self.m, self.c = cfg, m, c
        self.state, self.layout, self.X = build_array_prov(enc, sig, m, c, a, branch_dev, branch_in, cfg, e3, n_mvm)
        self.g_min = cfg.g_min
        W = self.state.W
        R, C = W.shape
        Vc = np.clip(c * W.reshape(R, C // m, m).sum(axis=2) / m, -1.0, 1.0)
        V = np.concatenate([W, Vc], axis=1)
        s_d = cfg.g_max - cfg.g_min
        self.tgt = (cfg.g_min + s_d * np.maximum(V, 0.0), cfg.g_min + s_d * np.maximum(-V, 0.0))

    def at(self, t):
        st, ly = self.state, self.layout
        M, _ = encodings.effective_matrix(st, ly, float(t), False, self.cfg)
        r = checksum.residuals(self.X @ M, ly).astype(np.float32).astype(np.float64)
        self.s = encodings._ratio_scale(st, float(t), True)
        g_t = conductance_at(st.g0, st.nu, float(t))
        self.t = float(t)
        self.Gp, self.Gn = g_t[:, ly.pos_cols], g_t[:, ly.neg_cols]
        self.L = M
        return r, self.s

    def drift_G(self, pol, rows, cols, dnu):
        pc = (self.layout.pos_cols if pol == 0 else self.layout.neg_cols)[cols]
        g0, nu = self.state.g0[rows, pc], self.state.nu[rows, pc]
        return conductance_at(g0, nu + dnu, self.t)

    def ref_scale(self, kind, dnu=0.0):
        if kind == "stuck":
            return 1.0
        ref = self.state.ref_ratio
        return float(ref.g0 / conductance_at(np.array(ref.g0), np.array(ref.nu + dnu), self.t))


# ---------------------------------------------------------------------------
# fault instances and the change of the column outputs
# ---------------------------------------------------------------------------


def draw_instance(rng, R, C, K, m):
    """Positions of the instance of one array, drawn in a fixed order and shared by every class."""
    P = 2 * (C + K)
    out = {"i": int(rng.integers(0, R)), "j": int(rng.integers(0, C)), "k": int(rng.integers(0, K)),
           "pol": int(rng.integers(0, 2)), "sgn": 1.0 - 2.0 * int(rng.integers(0, 2)),
           "p": int(rng.integers(1, P))}
    out["cells"] = rng.choice(R * m * 2, size=8, replace=False)
    return out


def far_level(tgt, low, high):
    """The farther of the two stuck levels from the device's target."""
    return high if tgt - low < high - tgt else low


def device_cells(fam, par, ins, C, m):
    if fam in ("device", "drift") and par["loc"] in ("data", "checksum"):
        col = ins["j"] if par["loc"] == "data" else C + ins["k"]
        return [(ins["i"], col, ins["pol"])]
    cells = []
    for idx in ins["cells"][: par["k"]]:
        row, rem = divmod(int(idx), 2 * m)
        cells.append((row, ins["k"] * m + rem // 2, rem % 2))
    return cells


def column_change(view, fam, par, ins, C, K, m, lv):
    """(cols, dY, dG): affected logical columns, the change of their outputs (N x len(cols), direct units) and the
    summed |change| of the faulted device conductances (cells only), for every class acting on cells, lines,
    inputs or drift."""
    Gp, Gn, L, X = view.Gp, view.Gn, view.L, view.X
    N, R = X.shape
    if fam in ("device", "multi") or (fam == "drift" and par["loc"] != "row"):
        dl, dg = {}, 0.0
        for (i, col, pol) in device_cells(fam, par, ins, C, m):
            Gold = (Gp if pol == 0 else Gn)[i, col]
            kind = par.get("kind", "far")
            if fam == "drift":
                Gnew = float(view.drift_G(pol, np.array([i]), np.array([col]), par["dnu"])[0])
            elif kind == "flip":
                Gnew = (Gn if pol == 0 else Gp)[i, col]          # the pair swapped: each device reads the other
            elif kind == "low":
                Gnew = lv[0]
            elif kind == "high":
                Gnew = lv[1]
            elif kind == "far":
                Gnew = far_level(view.tgt[pol][i, col], lv[0], lv[1])
            else:
                Gnew = Gold + ins["sgn"] * par["d"]
            if kind == "flip":
                dL = -2.0 * L[i, col]
                dg += 2.0 * abs(Gnew - Gold)                      # both devices of the pair change by |L_ij|
            else:
                dL = (Gnew - Gold) * (1.0 if pol == 0 else -1.0)
                dg += abs(Gnew - Gold)
            dl.setdefault(col, []).append((i, dL))
        cols = np.array(sorted(dl))
        dY = np.zeros((N, len(cols)))
        for q_, col in enumerate(cols):
            for i, dL in dl[col]:
                dY[:, q_] += X[:, i] * dL
        return cols, dY, dg
    if fam == "drift":                                            # a whole row with abnormal drift
        i = ins["i"]
        cc = np.arange(C + K)
        rr = np.full(C + K, i)
        dL = (view.drift_G(0, rr, cc, par["dnu"]) - Gp[i]) - (view.drift_G(1, rr, cc, par["dnu"]) - Gn[i])
        return cc, X[:, i:i + 1] * dL[None, :], float("nan")
    if fam == "row":
        i = ins["i"]
        if par["kind"] == "both_low":
            dL = -L[i]                                            # both devices at the low level
        elif par["kind"] == "pos_high":
            dL = lv[1] - Gp[i]
        else:
            dL = lv[0] - Gp[i]
        return np.arange(C + K), X[:, i:i + 1] * dL[None, :], float("nan")
    if fam == "bitline":
        col = ins["j"] if par["loc"] == "data" else C + ins["k"]
        rows = np.arange(R // 2, R) if par["half"] else np.arange(R)
        dL = -Gp[rows, col] if ins["pol"] == 0 else Gn[rows, col]
        return np.array([col]), (X[:, rows] @ dL)[:, None], float("nan")
    if fam == "wordline":
        i = ins["i"]
        p = 0 if par["whole"] else ins["p"]
        lc = np.arange(C + K)
        lost_p = (2 * lc) >= p
        lost_n = (2 * lc + 1) >= p
        dL = -Gp[i] * lost_p + Gn[i] * lost_n
        keep = lost_p | lost_n
        return lc[keep], X[:, i:i + 1] * dL[None, keep], float("nan")
    if fam == "input":
        i = ins["i"]
        dx = (1.0 - X[:, i]) if par["kind"] == "stuck1" else par["g"] * X[:, i]
        return np.arange(C + K), dx[:, None] * L[i][None, :], float("nan")
    if fam == "bridge":
        if par["kind"] == "bitline":
            q = ins["p"] - 1                                      # physical columns q and q + 1
            Gq = Gp[:, q // 2] if q % 2 == 0 else Gn[:, q // 2]
            Gq1 = Gp[:, (q + 1) // 2] if (q + 1) % 2 == 0 else Gn[:, (q + 1) // 2]
            dI = X @ ((Gq1 - Gq) / 2.0)                           # both lines carry the mean of the two currents
            out = {}
            for qq, d_ in ((q, dI), (q + 1, -dI)):
                lcol, sign = qq // 2, (1.0 if qq % 2 == 0 else -1.0)
                out[lcol] = out.get(lcol, 0.0) + sign * d_
            cols = np.array(sorted(out))
            return cols, np.stack([out[c_] for c_ in cols], axis=1), float("nan")
        i = min(ins["i"], R - 2)                                  # rows i and i + 1 driven at the mean input
        dx = (X[:, i + 1] - X[:, i]) / 2.0
        return np.arange(C + K), dx[:, None] * (L[i] - L[i + 1])[None, :], float("nan")
    raise ValueError(fam)


def readout_columns(par, ins, C, m):
    if par["loc"] == "data":
        return np.array([ins["j"]])
    if par["loc"] == "checksum":
        return np.array([C + ins["k"]])
    g = ins["k"]
    return np.concatenate([np.arange(g * m, (g + 1) * m), [C + g]])


def groups_and_weights(cols, C, m, c):
    """Affected groups, the weights A (len(cols) x len(groups)) of the residual change dY @ A (1 for the checksum
    column, -c/m for a data column), and the integer weights Az of z = m code_ck - c sum_j code_j."""
    lam = c / m
    grp = np.where(cols >= C, cols - C, cols // m)
    groups = np.unique(grp)
    A = np.zeros((len(cols), len(groups)))
    Az = np.zeros((len(cols), len(groups)), np.int64)
    pos = {g: q_ for q_, g in enumerate(groups)}
    for q_, (col, g) in enumerate(zip(cols, grp)):
        A[q_, pos[g]] = 1.0 if col >= C else -lam
        Az[q_, pos[g]] = m if col >= C else -c
    return groups, A, Az


def code_stat(cd, C, K, m, c):
    """Digitized group statistic in code units, z = m code_ck - c sum_j code_j (the residual is z q / m)."""
    N = cd.shape[0]
    return m * cd[:, C:] - c * cd[:, :C].reshape(N, K, m).sum(axis=2)


def quantize(v, q, bits):
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return np.clip(np.round(v / q), lo, hi).astype(np.int64)


def readout_codes(codes, v, par, q, bits):
    """Faulted codes of the affected columns; v the column outputs in readout units (s y or y)."""
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    kind = par["kind"]
    if kind == "bit":
        u = codes & ((1 << bits) - 1)
        u = (u | (1 << par["bit"])) if par["value"] else (u & ~(1 << par["bit"]))
        u = u & ((1 << bits) - 1)
        return np.where(u >= 2 ** (bits - 1), u - 2 ** bits, u)
    if kind == "offset":
        return np.clip(codes + par["lsb"], lo, hi)
    if kind == "gain":
        return quantize((1.0 + par["g"]) * v, q, bits)
    return np.zeros_like(codes)                                   # dead: the column reads 0


def readout_analog(v, par, q):
    """Change of the analog column outputs (readout units) for the readout faults that exist without an ADC."""
    kind = par["kind"]
    if kind == "offset":
        return np.full_like(v, par["lsb"] * q)
    if kind == "gain":
        return par["g"] * v
    return -v                                                     # dead


# ---------------------------------------------------------------------------
# bands
# ---------------------------------------------------------------------------


def law_sigmas(conf, e9, t_grid, rows=None):
    """Absolute sigma of the band's law per readout and t (E9's law, read noise included)."""
    _, _, dname, g_min, m, c = conf
    law = MeasuredLaw(MODELS[dname], g_min, e9.w_sigma, e9.R, e9.g_ref, rows or e9.law_rows, e9.law_seed,
                      read_noise=True)
    return {ro: np.asarray(law.sigma_r(m, c, t_grid, ro == "ratio")) for ro in ("ratio", "direct")}


def digital_rho(sig, q, m, c):
    cq = (1.0 + c * c / m) / 12.0
    v = np.sqrt(sig ** 2 + cq * q * q)
    return v / v[0]


def calibrate(make_cal, n_cal, t_grid, m, c, C, K, fpr0, bits, fs_factor, readouts):
    """theta0 of the analog residual (t0), the ADC full scale per readout (largest |v| over every t of the
    calibration ensemble, v = s y or y) and theta_z of the digitized statistic at t0 per readout."""
    st0, vmax = [], {ro: 0.0 for ro in readouts}
    for a in range(n_cal):
        v = make_cal(a)
        for ti, t in enumerate(t_grid):
            r, s = v.at(t)
            Y = v.X @ v.L
            if ti == 0:
                st0.append(np.abs(r).ravel())
            ay = float(np.abs(Y).max())
            for ro in readouts:
                vmax[ro] = max(vmax[ro], ay * (s if ro == "ratio" else 1.0))
    theta0 = float(np.quantile(np.concatenate(st0), 1.0 - fpr0))
    del st0
    FS = {ro: fs_factor * vmax[ro] for ro in readouts}
    q = {ro: FS[ro] / 2 ** bits for ro in readouts}
    uz = {ro: [] for ro in readouts}
    for a in range(n_cal):
        v = make_cal(a)
        v.at(t_grid[0])
        Y = v.X @ v.L
        for ro in readouts:
            uz[ro].append(np.abs(code_stat(quantize(Y, q[ro], bits), C, K, m, c)).ravel())
    theta_z, mass = {}, {}
    for ro in readouts:
        allz = np.concatenate(uz[ro])
        theta_z[ro] = float(np.quantile(allz, 1.0 - fpr0))
        mass[ro] = float(np.mean(allz == theta_z[ro]))
    return theta0, FS, q, theta_z, mass


# ---------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------


class FaultEngine:
    """Applies every class to one array view at one time point; returns alarm counts per readout and datapath."""

    def __init__(self, classes, C, K, m, c, bits, q, levels, datapaths):
        self.classes, self.C, self.K, self.m, self.c = classes, C, K, m, c
        self.lam = c / m
        self.bits, self.q, self.lv, self.datapaths = bits, q, levels, datapaths
        self.audit_tol = 1e-9

    def base(self, view, r, s, thr_a, thr_d, readouts):
        X, C, K, m = view.X, self.C, self.K, self.m
        Y = X @ view.L
        out = {}
        for ro in readouts:
            sr = s if ro == "ratio" else 1.0
            u = sr * r
            v = sr * Y
            cd = quantize(v, self.q[ro], self.bits)
            uz = code_stat(cd, C, K, m, self.c)
            out[ro] = {"sr": sr, "u": u, "v": v, "cd": cd, "uz": uz, "q": self.q[ro],
                       "ex": {"analog": np.abs(u) > thr_a[ro], "digital": np.abs(uz) > thr_d[ro]},
                       "thr": {"analog": thr_a[ro], "digital": thr_d[ro]}}
        return Y, out

    def _counts(self, b, dp, groups, stat_f):
        ex0 = b["ex"][dp]
        af = (np.abs(stat_f) > b["thr"][dp]).any(axis=1)
        a0 = ex0[:, groups].any(axis=1)
        others = np.ones(self.K, bool)
        others[groups] = False
        oth = ex0[:, others].any(axis=1) if others.any() else np.zeros_like(af)
        return [int(af.sum()), int(a0.sum()), int((af & ~a0).sum()), int((af | oth).sum())]

    def apply(self, view, Y, base, ins, cls):
        """{(readout, datapath): [faulted, fault-free, new, array-level faulted, clipped codes, codes]}, the
        affected groups and the summed |dG| of faulted devices."""
        name, fam, par = cls
        C, K, m, c, bits = self.C, self.K, self.m, self.c, self.bits
        res = {}
        lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        if fam == "reference":
            groups = np.arange(K)
            for ro, b in base.items():
                if ro != "ratio":
                    continue
                s_f = view.ref_scale(par["kind"], par.get("dnu", 0.0))
                if "analog" in self.datapaths:
                    res[(ro, "analog")] = self._counts(b, "analog", groups, (s_f / b["sr"]) * b["u"]) + [0, 0]
                if "digital" in self.datapaths:
                    cf = quantize(s_f * Y, b["q"], bits)
                    res[(ro, "digital")] = self._counts(b, "digital", groups, code_stat(cf, C, K, m, c)) + \
                        [int(((cf == lo) | (cf == hi)).sum()), int(cf.size)]
            return res, groups, float("nan")
        if fam == "readout":
            cols = readout_columns(par, ins, C, m)
            groups, A, Az = groups_and_weights(cols, C, m, c)
            for ro, b in base.items():
                if par["kind"] != "bit" and "analog" in self.datapaths:
                    du = readout_analog(b["v"][:, cols], par, b["q"]) @ A
                    res[(ro, "analog")] = self._counts(b, "analog", groups, b["u"][:, groups] + du) + [0, 0]
                if "digital" in self.datapaths:
                    cf = readout_codes(b["cd"][:, cols], b["v"][:, cols], par, b["q"], bits)
                    uzf = b["uz"][:, groups] + (cf - b["cd"][:, cols]) @ Az
                    res[(ro, "digital")] = self._counts(b, "digital", groups, uzf) + \
                        [int(((cf == lo) | (cf == hi)).sum()), int(cf.size)]
            return res, groups, float("nan")
        cols, dY, dg = column_change(view, fam, par, ins, C, K, m, self.lv)
        groups, A, Az = groups_and_weights(cols, C, m, c)
        dr = dY @ A
        for ro, b in base.items():
            if "analog" in self.datapaths:
                res[(ro, "analog")] = self._counts(b, "analog", groups, b["u"][:, groups] + b["sr"] * dr) + [0, 0]
            if "digital" in self.datapaths:
                cf = quantize(b["v"][:, cols] + b["sr"] * dY, b["q"], bits)
                uzf = b["uz"][:, groups] + (cf - b["cd"][:, cols]) @ Az
                res[(ro, "digital")] = self._counts(b, "digital", groups, uzf) + \
                    [int(((cf == lo) | (cf == hi)).sum()), int(cf.size)]
        return res, groups, dg


# ---------------------------------------------------------------------------
# end-to-end audit and self-tests
# ---------------------------------------------------------------------------


def faulted_state(view, ins, cls, eng):
    """The faulted read conductances (both polarities) and inputs, built directly from the class definition."""
    name, fam, par = cls
    X, C, K, m, lv = view.X, eng.C, eng.K, eng.m, eng.lv
    R = X.shape[1]
    Gp, Gn = view.Gp.copy(), view.Gn.copy()
    Xf = X.copy()
    if fam in ("device", "multi") or (fam == "drift" and par["loc"] != "row"):
        for (i, col, pol) in device_cells(fam, par, ins, C, m):
            tgt = Gp if pol == 0 else Gn
            if fam == "drift":
                tgt[i, col] = float(view.drift_G(pol, np.array([i]), np.array([col]), par["dnu"])[0])
                continue
            kind = par.get("kind", "far")
            if kind == "flip":
                Gp[i, col], Gn[i, col] = view.Gn[i, col], view.Gp[i, col]
            elif kind == "low":
                tgt[i, col] = lv[0]
            elif kind == "high":
                tgt[i, col] = lv[1]
            elif kind == "far":
                tgt[i, col] = lv[1] if view.tgt[pol][i, col] < 0.5 * (lv[0] + lv[1]) else lv[0]
            else:
                tgt[i, col] = (view.Gp if pol == 0 else view.Gn)[i, col] + ins["sgn"] * par["d"]
    elif fam == "drift":
        i = ins["i"]
        cc = np.arange(C + K)
        Gp[i] = view.drift_G(0, np.full(C + K, i), cc, par["dnu"])
        Gn[i] = view.drift_G(1, np.full(C + K, i), cc, par["dnu"])
    elif fam == "row":
        i = ins["i"]
        if par["kind"] == "both_low":
            Gp[i], Gn[i] = lv[0], lv[0]
        elif par["kind"] == "pos_high":
            Gp[i] = lv[1]
        else:
            Gp[i] = lv[0]
    elif fam == "bitline":
        col = ins["j"] if par["loc"] == "data" else C + ins["k"]
        rows = slice(R // 2, R) if par["half"] else slice(0, R)
        (Gp if ins["pol"] == 0 else Gn)[rows, col] = 0.0
    elif fam == "wordline":
        i = ins["i"]
        p = 0 if par["whole"] else ins["p"]
        phys = np.empty((R, 2 * (C + K)))
        phys[:, 0::2], phys[:, 1::2] = Gp, Gn                      # E1's physical order
        phys[i, p:] = 0.0
        Gp, Gn = phys[:, 0::2].copy(), phys[:, 1::2].copy()
    elif fam == "input":
        i = ins["i"]
        Xf[:, i] = 1.0 if par["kind"] == "stuck1" else (1.0 + par["g"]) * X[:, i]
    elif fam == "bridge":
        if par["kind"] == "bitline":
            q = ins["p"] - 1
            phys = np.empty((R, 2 * (C + K)))
            phys[:, 0::2], phys[:, 1::2] = Gp, Gn
            mean = 0.5 * (phys[:, q] + phys[:, q + 1])
            phys[:, q], phys[:, q + 1] = mean, mean
            Gp, Gn = phys[:, 0::2].copy(), phys[:, 1::2].copy()
        else:
            i = min(ins["i"], R - 2)
            mx = 0.5 * (X[:, i] + X[:, i + 1])
            Xf[:, i], Xf[:, i + 1] = mx, mx
    return Gp, Gn, Xf


def codes_bitwise(codes, par, bits):
    """Independent reference of a stuck bit: the bit pattern of each code in two's complement as a string."""
    out = np.empty_like(codes)
    b = par["bit"]
    for idx, cv in np.ndenumerate(codes):
        s = list(format(int(cv) & ((1 << bits) - 1), f"0{bits}b"))
        s[bits - 1 - b] = str(par["value"])
        u = int("".join(s), 2)
        out[idx] = u - (1 << bits) if s[0] == "1" else u
    return out


def audit_one(view, Y, base, ins, cls, eng):
    """End-to-end check of one instance: the faulted array built from scratch (conductances, inputs, every column
    output, code and group statistic formed again), against the incremental arithmetic of the engine. Returns the
    largest difference of a group statistic, the codes that differ by a rounding tie, the affected codes compared,
    and the alarm counts that differ beyond the inferences with such a code. Differences are returned relative to
    their tolerance (pass: at most 1)."""
    name, fam, par = cls
    X, C, K, m, c, bits = view.X, eng.C, eng.K, eng.m, eng.c, eng.bits
    N = X.shape[0]
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    res_inc, groups, _ = eng.apply(view, Y, base, ins, cls)
    worst, ndiff, ncmp, adiff = 0.0, 0, 0, 0
    tol = eng.audit_tol
    for ro, b in base.items():
        if fam == "reference" and ro != "ratio":
            continue
        sr = b["sr"]
        # outputs and residuals from scratch, in readout units: fault-free (r0_s) and faulted (r_f)
        Gp0, Gn0 = view.Gp, view.Gn
        r0_s = sr * (X @ group_defect(Gp0 - Gn0, m, c, C))
        if fam == "reference":
            s_f = view.ref_scale(par["kind"], par.get("dnu", 0.0))
            v_f = s_f * (X @ (Gp0 - Gn0))
            r_f = (s_f / sr) * r0_s
        elif fam == "readout":
            v_f = sr * (X @ (Gp0 - Gn0))
            cols = readout_columns(par, ins, C, m)
            if par["kind"] != "bit":
                kind = par["kind"]
                vc = v_f[:, cols]
                v_f[:, cols] = vc + par["lsb"] * b["q"] if kind == "offset" else \
                    ((1.0 + par["g"]) * vc if kind == "gain" else 0.0 * vc)
            r_f = v_f[:, C:] - (c / m) * v_f[:, :C].reshape(N, K, m).sum(axis=2)
            r0_s = sr * (X @ (Gp0 - Gn0))
            r0_s = r0_s[:, C:] - (c / m) * r0_s[:, :C].reshape(N, K, m).sum(axis=2)
        else:
            Gp, Gn, Xf = faulted_state(view, ins, cls, eng)
            v_f = sr * (Xf @ (Gp - Gn))
            r_f = sr * (Xf @ group_defect(Gp - Gn, m, c, C))
        for dp in eng.datapaths:
            if (ro, dp) not in res_inc:
                continue
            if dp == "analog":
                other = np.setdiff1d(np.arange(K), groups)
                if len(other):
                    worst = max(worst, float(np.abs(r_f[:, other] - r0_s[:, other]).max()) / tol)
                # the engine's change of the affected groups against the change formed from scratch
                if fam == "reference":
                    eng_d = (view.ref_scale(par["kind"], par.get("dnu", 0.0)) / sr - 1.0) * b["u"]
                elif fam == "readout":
                    cols = readout_columns(par, ins, C, m)
                    g_, A_, _ = groups_and_weights(cols, C, m, c)
                    eng_d = readout_analog(b["v"][:, cols], par, b["q"]) @ A_
                else:
                    cols_, dY, _ = column_change(view, fam, par, ins, C, K, m, eng.lv)
                    g_, A_, _ = groups_and_weights(cols_, C, m, c)
                    eng_d = sr * (dY @ A_)
                if fam == "reference":
                    eng_d = eng_d[:, groups]
                    # the base residual of the provisional model is rounded to float32 (as E3.1 stores it)
                    tol_ref = tol + 2.0 ** -22 * float(np.abs(eng_d).max())
                    worst = max(worst, float(np.abs(eng_d - (r_f - r0_s)[:, groups]).max()) / tol_ref)
                else:
                    worst = max(worst, float(np.abs(eng_d - (r_f - r0_s)[:, groups]).max()) / tol)
                af = (np.abs(b["u"][:, groups] + (r_f - r0_s)[:, groups]) > b["thr"][dp]).any(axis=1)
                adiff += abs(int(af.sum()) - res_inc[(ro, dp)][0])
                continue
            # digitized datapath from scratch
            if fam == "readout" and par["kind"] == "bit":
                cd_f = quantize(sr * (X @ (view.Gp - view.Gn)), b["q"], bits)
                cols = readout_columns(par, ins, C, m)
                cd_f[:, cols] = codes_bitwise(cd_f[:, cols], par, bits)
            elif fam == "readout" and par["kind"] == "offset":
                cd_f = quantize(sr * (X @ (view.Gp - view.Gn)), b["q"], bits)
                cols = readout_columns(par, ins, C, m)
                cd_f[:, cols] = np.minimum(np.maximum(cd_f[:, cols] + par["lsb"], lo), hi)
            else:
                cd_f = quantize(v_f, b["q"], bits)
            cols_all = np.flatnonzero((cd_f != b["cd"]).any(axis=0))
            z_f = code_stat(cd_f, C, K, m, c)
            other = np.setdiff1d(np.arange(K), groups)
            # codes outside the affected groups must be unchanged up to rounding ties
            grp_of = np.where(cols_all >= C, cols_all - C, cols_all // m)
            if len(other) and np.isin(grp_of, other).any():
                ties = int((cd_f[:, cols_all[np.isin(grp_of, other)]] != b["cd"][:, cols_all[np.isin(grp_of, other)]]).sum())
                ndiff += ties
            af = (np.abs(z_f[:, groups]) > b["thr"][dp]).any(axis=1)
            # the incremental codes of the affected columns
            if fam == "reference":
                inc = quantize(view.ref_scale(par["kind"], par.get("dnu", 0.0)) * Y, b["q"], bits)
                aff_cols = np.arange(C + K)
            elif fam == "readout":
                aff_cols = readout_columns(par, ins, C, m)
                inc = b["cd"].copy()
                inc[:, aff_cols] = readout_codes(b["cd"][:, aff_cols], b["v"][:, aff_cols], par, b["q"], bits)
            else:
                aff_cols, dY, _ = column_change(view, fam, par, ins, C, K, m, eng.lv)
                inc = b["cd"].copy()
                inc[:, aff_cols] = quantize(b["v"][:, aff_cols] + sr * dY, b["q"], bits)
            d_ = int((inc[:, aff_cols] != cd_f[:, aff_cols]).sum())
            ndiff += d_
            ncmp += N * len(aff_cols)
            rows_tie = int((inc != cd_f).any(axis=1).sum())
            adiff += max(0, abs(int(af.sum()) - res_inc[(ro, dp)][0]) - rows_tie)
    return worst, ndiff, ncmp, adiff


def selftest(log):
    """Unit tests of the definitions against independent formulations; returns True when every test passes."""
    ok = True
    # two's complement stuck bits against bit strings, every code of 8 and 10 bits
    for bits in (8, 10):
        codes = np.arange(-(2 ** (bits - 1)), 2 ** (bits - 1), dtype=np.int64)
        for b in range(bits):
            for v in (0, 1):
                par = {"kind": "bit", "bit": b, "value": v}
                ok &= bool(np.array_equal(readout_codes(codes, codes * 1.0, par, 1.0, bits),
                                          codes_bitwise(codes, par, bits)))
    if True:
        c8 = np.arange(-128, 128, dtype=np.int64)
        for b in range(8):
            for v in (0, 1):
                u = c8.astype(np.int8).view(np.uint8).copy()
                u = (u | np.uint8(1 << b)) if v else (u & np.uint8(255 - (1 << b)))
                ok &= bool(np.array_equal(readout_codes(c8, c8 * 1.0, {"kind": "bit", "bit": b, "value": v}, 1.0, 8),
                                          u.view(np.int8).astype(np.int64)))
    # the physical order of E1's differential layout (word-line and bit-line bridges rely on it)
    cfg = E1Config()
    W = np.clip(np.random.default_rng(1).normal(0.0, 0.5, (8, 32)), -1, 1)
    _st, ly = encodings.build("b", W, 16, 0.02, np.random.default_rng(2), cfg)
    ok &= bool(np.array_equal(ly.pos_cols, 2 * np.arange(34)) and np.array_equal(ly.neg_cols, 2 * np.arange(34) + 1))
    # the residual change of the weights against checksum.residuals
    rng = np.random.default_rng(3)
    for c in (1, 2):
        ly2 = encodings.ColumnLayout("b", 8, 32, 16, 2, c / 16, 34)
        Yb = rng.normal(size=(5, 34))
        cols = np.array([3, 20, 33])
        dY = rng.normal(size=(5, 3))
        Yf = Yb.copy()
        Yf[:, cols] += dY
        groups, A, Az = groups_and_weights(cols, 32, 16, c)
        d_ref = checksum.residuals(Yf, ly2) - checksum.residuals(Yb, ly2)
        ok &= bool(np.allclose(d_ref[:, groups], dY @ A, atol=1e-12))
        cd = rng.integers(-100, 100, (5, 34))
        ok &= bool(np.array_equal(code_stat(cd, 32, 2, 16, c), (cd[:, 32:] << 4) - c * cd[:, :32].reshape(5, 2, 16).sum(2)))
    # the farther level
    ok &= far_level(0.05, 0.0, 1.0) == 1.0 and far_level(0.8, 0.0, 1.0) == 0.0
    log.info("self-tests of the class definitions (stuck bits against bit strings and int8, physical layout, "
             "residual weights, z against the RTL form, farther level): %s", "PASS" if ok else "FAIL")
    return ok


# ---------------------------------------------------------------------------
# one configuration
# ---------------------------------------------------------------------------


def config_rows(conf, e9, e91, classes, t_grid, make_eval, make_cal, n_cal, sig_law, log, fpr0, ref):
    """Run one configuration: calibration, base band counts, every class on every evaluation array."""
    tc = time.perf_counter()
    name, stats, _dm, _g, m, c = conf
    C, K, N = e9.C, e9.C // m, e9.n_mvm
    T = len(t_grid)
    ros = e91.readouts
    theta0, FS, q, theta_z, mass_z = calibrate(make_cal, n_cal, t_grid, m, c, C, K, fpr0, e91.adc_bits, e91.fs_factor,
                                               ros)
    ok_th, msg = ref.theta(name, theta0) if ref is not None else (True, "no reference")
    log.info("%s: theta0 %.10g (%s); calibration %.1f s", name, theta0, msg, time.perf_counter() - tc)
    if not ok_th:
        raise RuntimeError(f"{name}: theta0 differs from the reference: {msg}")
    rho = {ro: sig_law[ro] / sig_law[ro][0] for ro in ros}
    rho_d = {ro: digital_rho(sig_law[ro], q[ro], m, c) for ro in ros}
    thr_a = {ro: theta0 * rho[ro] for ro in ros}
    thr_d = {ro: theta_z[ro] * rho_d[ro] for ro in ros}
    cq = (1.0 + c * c / m) / 12.0
    q_share = {ro: cq * q[ro] ** 2 / sig_law[ro][0] ** 2 for ro in ros}
    for ro in ros:
        log.info("%s, %s readout: ADC %d bits, full scale %.4f, LSB %.5f, theta_z %.6g (theta_z q/m %.6g), "
                 "quantization variance %.4f of sigma(t0)^2", name, ro, e91.adc_bits, FS[ro], q[ro], theta_z[ro],
                 theta_z[ro] * q[ro] / m, q_share[ro])
    eng = FaultEngine(classes, C, K, m, c, e91.adc_bits, q, (e91.level_low, e91.level_high), e91.datapaths)
    eng.audit_tol = e91.audit_tol
    n_eval = e91.n_eval
    F = len(classes)
    keys = [(ro, dp) for ro in ros for dp in e91.datapaths]
    cnt = {k_: np.zeros((n_eval, T, K), np.int32) for k_ in keys}
    anyc = {k_: np.zeros((n_eval, T), np.int32) for k_ in keys}
    clipb = {ro: np.zeros((n_eval, T), np.int64) for ro in ros}
    rec = {k_: np.full((F, n_eval, T, 6), -1, np.int64) for k_ in keys}
    dg0 = np.full((F, n_eval), np.nan)
    ngroups = np.zeros((F, n_eval), np.int16)
    pos = {f: np.zeros(n_eval) for f in ("i", "j", "k", "pol", "sgn", "p")}
    cells = np.zeros((n_eval, 8), np.int32)
    s_eval = np.zeros((n_eval, T))
    audit = []
    for a in range(n_eval):
        view = make_eval(a)
        rng = np.random.default_rng(np.random.SeedSequence([e91.seed_base, e91.branch_fault, m, c, a]))
        ins = draw_instance(rng, e9.R, C, K, m)
        for f in pos:
            pos[f][a] = ins[f]
        cells[a] = ins["cells"]
        for ti, t in enumerate(t_grid):
            r, s = view.at(t)
            s_eval[a, ti] = s
            Y, base = eng.base(view, r, s, {ro: thr_a[ro][ti] for ro in ros}, {ro: thr_d[ro][ti] for ro in ros}, ros)
            lo, hi = -(2 ** (e91.adc_bits - 1)), 2 ** (e91.adc_bits - 1) - 1
            for ro in ros:
                b = base[ro]
                clipb[ro][a, ti] = int(((b["cd"] == lo) | (b["cd"] == hi)).sum())
                for dp in e91.datapaths:
                    ex = b["ex"][dp]
                    cnt[(ro, dp)][a, ti] = ex.sum(axis=0)
                    anyc[(ro, dp)][a, ti] = ex.any(axis=1).sum()
            for fi, cls in enumerate(classes):
                res, groups, dg = eng.apply(view, Y, base, ins, cls)
                ngroups[fi, a] = len(groups)
                if ti == 0:
                    dg0[fi, a] = dg
                for k_, v_ in res.items():
                    rec[k_][fi, a, ti] = v_
                if a < e91.n_audit and ti in (0, T - 1):
                    worst, ndiff, ncmp, adiff = audit_one(view, Y, base, ins, cls, eng)
                    audit.append({"configuration": name, "class": cls[0], "array": a, "t_rel": t,
                                  "max_diff_over_tol": worst, "codes_differing": ndiff, "codes_compared": ncmp,
                                  "alarm_count_diff": adiff})
        if (a + 1) % 50 == 0 or a + 1 == n_eval:
            log.info("%s: %d of %d evaluation arrays (%.1f s)", name, a + 1, n_eval, time.perf_counter() - tc)

    r0 = ref.counts(name, theta0, {ro: cnt[(ro, "analog")] for ro in ros}) if ref is not None else \
        {"configuration": name, "status": "NOT RUN", "detail": "no reference"}
    records = {"t_rel": np.asarray(t_grid), "theta0": theta0, "s_eval": s_eval, "cells": cells, "ngroups": ngroups,
               "dg_t0": dg0, "class_names": np.array([cl[0] for cl in classes]),
               "fields": np.array(["faulted", "fault_free", "new", "array_faulted", "clipped", "codes"]),
               **{f"pos_{f}": v for f, v in pos.items()}}
    for ro in ros:
        records[f"FS_{ro}"], records[f"q_{ro}"], records[f"theta_z_{ro}"] = FS[ro], q[ro], theta_z[ro]
        records[f"clip_base_{ro}"] = clipb[ro]
    for (ro, dp) in keys:
        tag = f"{ro}_{dp}"
        records[f"thr_{tag}"] = (thr_a if dp == "analog" else thr_d)[ro]     # digital: units of z
        records[f"cnt_{tag}"] = cnt[(ro, dp)]
        records[f"any_{tag}"] = anyc[(ro, dp)]
        records[f"rec_{tag}"] = rec[(ro, dp)]
    cal = {"configuration": name, "statistics": stats, "m": m, "c": c, "theta0": theta0, "adc_bits": e91.adc_bits}
    for ro in ros:
        cal.update({f"FS_{ro}": FS[ro], f"lsb_{ro}": q[ro], f"theta_z_{ro}": theta_z[ro],
                    f"theta_code_{ro}": theta_z[ro] * q[ro] / m, f"mass_at_theta_z_{ro}": mass_z[ro],
                    f"quantization_share_t0_{ro}": q_share[ro],
                    f"sigma_law_t0_{ro}": float(sig_law[ro][0])})
    ff = []
    for (ro, dp) in keys:
        for ti, t in enumerate(t_grid):
            ff.append({"configuration": name, "readout": ro, "datapath": dp, "t_rel": t,
                       "threshold": float(records[f"thr_{ro}_{dp}"][ti]) * (1.0 if dp == "analog" else q[ro] / m),
                       "fpr": float(cnt[(ro, dp)][:, ti].sum() / (n_eval * N * K)),
                       "array_alarm": float(anyc[(ro, dp)][:, ti].sum() / (n_eval * N)),
                       "clipped_code_share": float(clipb[ro][:, ti].sum() / (n_eval * N * (C + K)))
                       if dp == "digital" else ""})
    return records, cal, ff, audit, r0


# ---------------------------------------------------------------------------
# summaries: the count rule on a window
# ---------------------------------------------------------------------------


class CountRule:
    """k*(n) on fault-free per-instance rates f (cached by f), and the mean power for faulted rates p."""

    def __init__(self, alpha, n_grid):
        self.alpha, self.n_grid, self.cache = alpha, n_grid, {}

    def kstar(self, f):
        key = f.tobytes()
        if key not in self.cache:
            ks, fa = [], []
            for n in self.n_grid:
                lo, hi = 1, n + 1                                    # smallest k with mean P(Bin(n, f) >= k) <= alpha
                while lo < hi:
                    mid = (lo + hi) // 2
                    if float(np.mean(binom.sf(mid - 1, n, f))) <= self.alpha:
                        hi = mid
                    else:
                        lo = mid + 1
                ks.append(lo)
                fa.append(float(np.mean(binom.sf(lo - 1, n, f))) if lo <= n else 0.0)
            self.cache[key] = (np.array(ks), np.array(fa))
        return self.cache[key]

    def power(self, f, p):
        ks, fa = self.kstar(f)
        pw = np.array([binom.sf(k - 1, n, p) if k <= n else np.zeros_like(p) for k, n in zip(ks, self.n_grid)])
        return ks, fa, pw                                            # pw: (len(n_grid), instances)


def n90_from(pw_mean, n_grid):
    hit = np.flatnonzero(pw_mean >= 0.9)
    return float(n_grid[hit[0]]) if len(hit) else float("inf")


def summarize(name, records, e9, e91, classes, t_grid, weights):
    """detection.csv, keep.csv and dmin.csv rows of one configuration."""
    N = e9.n_mvm
    n_grid = np.array([n for n in e91.n_grid if n <= N])
    a_ = (1.0 - e91.ci_level) / 2.0
    rule = CountRule(e91.alpha_window, n_grid)
    rows, keep, dmin = [], [], []
    n90, pw_at = {}, {}
    wsum = weights.sum(axis=1)

    def iv(x):
        b = weights @ x / wsum
        return float(np.quantile(b, a_)), float(np.quantile(b, 1 - a_))
    for fi, (cname, fam, par) in enumerate(classes):
        for ro in e91.readouts:
            for dp in e91.datapaths:
                tag = f"{ro}_{dp}"
                R_ = records[f"rec_{tag}"][fi]
                if R_[0, 0, 0] < 0:
                    continue                                         # class not defined on this readout/datapath
                for ti, t in enumerate(t_grid):
                    nf, n0, nn, nfa = (R_[:, ti, q_] / N for q_ in range(4))
                    f_arr = records[f"any_{tag}"][:, ti] / N
                    ex = nf - n0
                    row = {"configuration": name, "readout": ro, "datapath": dp, "class": cname, "family": fam,
                           "t_rel": t, "n_instances": len(nf), "groups_mean": float(records["ngroups"][fi].mean()),
                           "detection": float(nf.mean()), "detection_lo": iv(nf)[0], "detection_hi": iv(nf)[1],
                           "fault_free": float(n0.mean()), "excess": float(ex.mean()), "excess_lo": iv(ex)[0],
                           "excess_hi": iv(ex)[1], "attributable": float(nn.mean()), "attributable_lo": iv(nn)[0],
                           "attributable_hi": iv(nn)[1], "p_q10": float(np.quantile(nf, 0.1)),
                           "p_q50": float(np.quantile(nf, 0.5)), "p_q90": float(np.quantile(nf, 0.9)),
                           "array_detection": float(nfa.mean()), "array_fault_free": float(f_arr.mean())}
                    if fam in ("device", "multi"):
                        row["share_null_t0"] = float(np.mean(records["dg_t0"][fi] < e91.null_tol))
                    if dp == "digital":
                        row["clipped_code_share"] = float(R_[:, ti, 4].sum() / max(R_[:, ti, 5].sum(), 1))
                    for lvl, (f_, p_) in (("group", (n0, nf)), ("array", (f_arr, nfa))):
                        ks, fa, pw = rule.power(f_, p_)
                        pm = pw.mean(axis=1)
                        v90 = n90_from(pm, n_grid)
                        row[f"n90_{lvl}"] = v90
                        n90[(cname, ro, dp, ti, lvl)] = v90
                        for n_ in e91.n_report:
                            if n_ in n_grid:
                                q_ = int(np.flatnonzero(n_grid == n_)[0])
                                row[f"power_{lvl}_{n_}"] = float(pm[q_])
                                row[f"kstar_{lvl}_{n_}"] = int(ks[q_])
                                row[f"window_fpr_{lvl}_{n_}"] = float(fa[q_])
                        for ns in e91.n_star:
                            if ns in n_grid:
                                q_ = int(np.flatnonzero(n_grid == ns)[0])
                                lo_, hi_ = iv(pw[q_])
                                row[f"power_{lvl}_{ns}_lo"], row[f"power_{lvl}_{ns}_hi"] = lo_, hi_
                                pw_at[(cname, ro, dp, ti, lvl, ns)] = float(pm[q_])
                    rows.append(row)
                for lvl in ("group", "array"):
                    kr = {"configuration": name, "readout": ro, "datapath": dp, "class": cname, "family": fam,
                          "level": lvl, "n90_t0": n90[(cname, ro, dp, 0, lvl)]}
                    for ns in e91.n_star:
                        ok_t = [n90[(cname, ro, dp, ti, lvl)] <= ns for ti in range(len(t_grid))]
                        last = None
                        for ti, t in enumerate(t_grid):
                            if ok_t[ti]:
                                last = t
                            else:
                                break
                        first = next((t for ti, t in enumerate(t_grid) if ok_t[ti]), None)
                        kr[f"t_first_{ns}"] = first if first is not None else float("nan")
                        kr[f"t_keep_{ns}"] = last if last is not None else float("nan")
                        kr[f"detected_t0_{ns}"] = int(ok_t[0])
                        kr[f"detected_count_{ns}"] = int(sum(ok_t))
                    keep.append(kr)
    for loc, pre in (("data", "F1"), ("checksum", "F2")):
        for ro in e91.readouts:
            for dp in e91.datapaths:
                for ti, t in enumerate(t_grid):
                    for lvl in ("group", "array"):
                        for ns in e91.n_star:
                            if (f"{pre}_soft{SOFT_D[0]:g}", ro, dp, ti, lvl, ns) not in pw_at:
                                continue
                            pv = np.array([pw_at[(f"{pre}_soft{d:g}", ro, dp, ti, lvl, ns)] for d in SOFT_D])
                            dm, flag = float("nan"), ""
                            hit = np.flatnonzero(pv >= 0.9)
                            if len(hit) == 0:
                                flag = "above"
                            elif hit[0] == 0:
                                flag, dm = "floor", SOFT_D[0]
                            else:
                                j = hit[0]
                                z0, z1 = (float(ndtri(min(max(x, 1e-12), 1 - 1e-12))) for x in (pv[j - 1], pv[j]))
                                z9 = float(ndtri(0.9))
                                w = (z9 - z0) / (z1 - z0) if z1 > z0 else 1.0
                                dm = float(math.exp(math.log(SOFT_D[j - 1]) + w * (math.log(SOFT_D[j]) - math.log(SOFT_D[j - 1]))))
                            dmin.append({"configuration": name, "readout": ro, "datapath": dp, "device": loc,
                                         "level": lvl, "t_rel": t, "n_star": ns, "d_min": dm, "flag": flag,
                                         **{f"power_d{d:g}": v for d, v in zip(SOFT_D, pv)}})
    return rows, keep, dmin


# ---------------------------------------------------------------------------
# reference records (R0)
# ---------------------------------------------------------------------------


class E9Reference:
    """R0 against E9: theta0 of calibration.csv and the band counts of the records (per_time)."""

    def __init__(self, e9_run):
        self.run = ROOT / e9_run

    def _variant(self, name):
        conf = next(cf for cf in CONFIGS if cf[0] == name)
        v = {("hermes1", 0.05): "hermes1", ("hermes2", 0.05): "hermes2", ("pcmlike", 0.05): "pcmlike",
             ("hermes1", 0.0): "hermes1_gmin0"}[(conf[2], conf[3])]
        return v, conf[4], conf[5]

    def theta(self, name, theta0):
        variant, m, c = self._variant(name)
        cal = self.run / "calibration.csv"
        if not cal.exists():
            return False, "E9 calibration.csv not found"
        th = None
        with open(cal, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if (r["variant"], int(r["m"]), int(r["c"]), r["read_noise"]) == (variant, m, c, "per_time"):
                    th = float(r["theta0"])
        if th is None:
            return False, "no E9 row"
        return abs(th - theta0) <= 1e-12 * abs(th), f"E9 {th:.10g}"

    def counts(self, name, theta0, cnts):
        variant, m, c = self._variant(name)
        rec = self.run / "records" / f"{variant}_m{m}_c{c}.npz"
        if not rec.exists():
            return {"configuration": name, "status": "NOT RUN", "detail": "E9 records not found"}
        z = np.load(rec)
        nd = 0
        for ro, cn in cnts.items():
            nd += int((z[f"{ro}_per_time_cnt_band"][: cn.shape[0]] != cn).sum())
        return {"configuration": name, "status": "PASS" if nd == 0 else "FAIL",
                "detail": f"theta0 {theta0:.12g}; band counts differing {nd}"}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def file_hashes(paths):
    return {Path(q).relative_to(ROOT).as_posix():
            hashlib.sha256(Path(q).read_bytes()).hexdigest() if Path(q).exists() else None for q in paths}


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        keys = list(dict.fromkeys(k_ for r in rows for k_ in r))
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def bootstrap_weights(e91, m, c, n):
    rng = np.random.default_rng(np.random.SeedSequence([e91.seed_base, e91.branch_bootstrap, m, c]))
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(e91.n_boot)]).astype(np.float64)


INPUTS = ["E9.1/E9_1_fault_classes.py", "E9.1/E9_1_config.py", "E9.1/E9_1_protocol.md", "E9.1/independent/e91_check.py",
          "E9/E9_measured_statistics.py", "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py",
          "E3/E3_config.py",
          "E3/E3_validity_domain_scan.py", "E1/E1_config.py"]


def run(exp, configs, make_views, ref, args, e9, e91, extra_plan, extra=None):
    """Shared driver of E9.1 and E5.1; `extra(run_dir, log, smoke)` runs a further part and returns its ok flag."""
    classes = class_list(e91.adc_bits)
    inputs = [ROOT / "experiments" / n for n in INPUTS + extra_plan.get("inputs", [])] + \
        sorted((ROOT / "src" / "pcm_drift").glob("*.py"))
    h0 = file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print(f"{exp}: input files missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = {"e9": json.loads(json.dumps(dataclasses.asdict(e9))), "e91": json.loads(json.dumps(dataclasses.asdict(e91))),
            "configs": json.loads(json.dumps(configs)), "classes": json.loads(json.dumps(classes)),
            "smoke": args.smoke, **{k_: v_ for k_, v_ in extra_plan.items() if k_ != "inputs"}}
    prev = None
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        root = run_dir.parent.parent.parent if run_dir.parent.parent.name.lower() == "results" else run_dir.parent.parent
        log = io_utils.get_logger(exp, root / "logs" / exp / f"{exp}_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            diff = [k_ for k_ in h0 if prev["input_sha256"].get(k_) != h0[k_]]
            log.info("%s run %s: resume refused; differs from config.json: %s", exp, runstamp,
                     ", ".join((["plan"] if prev["plan"] != plan else []) + diff))
            return 1
        log.info("%s run %s resumed", exp, runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp=exp, suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger(exp, paths.logs / f"{exp}_{runstamp}.log")
        log.info("%s run %s starting (smoke=%s, %d configurations, %d fault classes)", exp, runstamp, args.smoke,
                 len(configs), len(classes))
        snap = io_utils.config_snapshot(e91, vars(args), {"runstamp": runstamp, "plan": plan,
                                                          "pcm_drift_version": pcm_drift.__version__,
                                                          "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    if not selftest(log):
        return 1
    t_start = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "records").mkdir(exist_ok=True)

    for conf in configs:
        part = run_dir / "partial" / f"{conf[0]}.json"
        if part.exists():
            log.info("configuration %s: kept from an earlier segment", conf[0])
            continue
        t_grid, make_eval, make_cal, n_cal, sig_law, fpr0 = make_views(conf)
        records, cal, ff, audit, r0 = config_rows(conf, e9, e91, classes, t_grid, make_eval, make_cal, n_cal,
                                                  sig_law, log, fpr0, None if args.smoke else ref)
        w = bootstrap_weights(e91, conf[4], conf[5], e91.n_eval)
        rows, keep, dmin = summarize(conf[0], records, e9, e91, classes, t_grid, w)
        tmp_npz = run_dir / "records" / f"{conf[0]}.tmp.npz"
        np.savez_compressed(tmp_npz, **records)
        tmp_npz.replace(run_dir / "records" / f"{conf[0]}.npz")
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps({"detection": rows, "keep": keep, "dmin": dmin, "cal": [cal], "fault_free": ff,
                                   "audit": audit, "r0": r0}), encoding="utf-8")
        tmp.replace(part)

    agg = {k_: [] for k_ in ("detection", "keep", "dmin", "cal", "fault_free", "audit")}
    r0s = []
    for conf in configs:
        d = json.loads((run_dir / "partial" / f"{conf[0]}.json").read_text(encoding="utf-8"))
        for k_ in agg:
            agg[k_] += d[k_]
        r0s.append(d["r0"])
    for nm in ("detection", "keep", "dmin", "audit"):
        write_csv(run_dir / f"{nm}.csv", agg[nm])
    write_csv(run_dir / "calibration.csv", agg["cal"])
    write_csv(run_dir / "fault_free.csv", agg["fault_free"])
    log.info("written: detection.csv (%d rows), keep.csv (%d), dmin.csv (%d), calibration.csv (%d), "
             "fault_free.csv (%d), audit.csv (%d)", len(agg["detection"]), len(agg["keep"]), len(agg["dmin"]),
             len(agg["cal"]), len(agg["fault_free"]), len(agg["audit"]))
    ok_extra = extra(run_dir, log, args.smoke) if extra is not None else True

    main_name = configs[0][0]
    for ro in e91.readouts:
        for dp in e91.datapaths:
            for lvl in ("group", "array"):
                ks = [r for r in agg["keep"] if r["configuration"] == main_name and r["readout"] == ro
                      and r["datapath"] == dp and r["level"] == lvl]
                for ns in e91.n_star:
                    ok_ = [r["class"] for r in ks if r[f"detected_t0_{ns}"]]
                    log.info("%s, %s readout, %s datapath, %s level: detected within %d inferences at t0 (window "
                             "false-alarm rate %.3g) for %d of %d classes: %s", main_name, ro, dp, lvl, ns,
                             e91.alpha_window, len(ok_), len(ks), ", ".join(ok_) if ok_ else "none")
    worst = max((r["max_diff_over_tol"] for r in agg["audit"]), default=0.0)
    cshare = max((r["codes_differing"] / r["codes_compared"] for r in agg["audit"] if r["codes_compared"]), default=0.0)
    adiff = sum(r["alarm_count_diff"] for r in agg["audit"])
    ok_audit = worst <= 1.0 and cshare <= e91.audit_code_share and adiff == 0
    log.info("R1 end-to-end audit of the fault arithmetic (%d instances): largest difference of a group statistic "
             "%.3g of its tolerance (%.0e; for a faulty reference cell plus the float32 rounding of the provisional "
             "residual), largest share of affected codes differing by a rounding tie %.2e (tolerance %.0e), alarm "
             "counts differing beyond the inferences with such a code %d: %s", len(agg["audit"]), worst,
             e91.audit_tol, cshare, e91.audit_code_share, adiff, "PASS" if ok_audit else "FAIL")
    for c_ in agg["cal"]:
        log.info("%s: quantization variance of the %d-bit datapath %.4f (ratio) and %.4f (direct) of sigma(t0)^2",
                 c_["configuration"], c_["adc_bits"], c_["quantization_share_t0_ratio"],
                 c_["quantization_share_t0_direct"])
    ok_r0 = True
    if args.smoke:
        log.info("R0 reproduction of the reference band counts: not applicable to a smoke run")
    else:
        for r_ in r0s:
            log.info("R0 %s: %s (%s)", r_["configuration"], r_["status"], r_["detail"])
        ok_r0 = all(r_["status"] == "PASS" for r_ in r0s)
        log.info("R0 reproduction of the reference band counts: %s", "PASS" if ok_r0 else "FAIL")
    h1 = file_hashes(inputs)
    ok_in = h1 == (h0 if prev is None else prev["input_sha256"])
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    shown = run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir
    log.info("%s run %s complete in %.1f s; every number above traces to %s", exp, runstamp,
             time.perf_counter() - t_start, shown)
    return 0 if (ok_audit and ok_in and ok_r0 and ok_extra) else 1


def measured_views(e9, e91, smoke):
    def make(conf):
        dev = MODELS[conf[2]]
        t_grid = t_grid_of(dev, e9)
        sig = law_sigmas(conf, e9, t_grid)
        make_eval = lambda a: MeasuredArray(conf, e9, e9.branch_eval, a, e9.n_mvm)  # noqa: E731
        make_cal = lambda a: MeasuredArray(conf, e9, e9.branch_cal, a, e9.n_mvm)  # noqa: E731
        return t_grid, make_eval, make_cal, e9.n_cal, sig, e9.fpr0
    return make


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E9.1")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e9 = E9Config()
    e91 = E91Config()
    configs = CONFIGS
    if args.smoke:
        e9 = dataclasses.replace(e9, n_mvm=300, n_cal=20, law_rows=20_000)
        e91 = dataclasses.replace(e91, n_eval=12, n_boot=200)
        configs = CONFIGS[:2]
    return run("E9.1", configs, measured_views(e9, e91, args.smoke), E9Reference("results/E9/20261220_0518"),
               args, e9, e91, {})


if __name__ == "__main__":
    sys.exit(main())
