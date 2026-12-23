#!/usr/bin/env python3
"""E14.1: the probe-corrected residual on the blocks of the trained network, through the digitized
datapath, against the faults that change the network's accuracy.

E14 checked the band on 70 blocks of a trained network with the analog residual, one device draw
per block and activations drawn at random. Here the same blocks of the retrained network (hwa) are
programmed eight times each (560 arrays) and read with the network's activations in their order of
arrival (every output position of an image, then the next image):
  - Datapath: 8-bit data columns and 10-bit checksum columns on one full scale per block, the
    largest column output of 16 further device draws of the block.
  - Statistics: the residual r, and r minus the part that a probe predicts. The probe is one input
    vector whose residual P is read now and then; an inference with input x is corrected by a P, a
    the size of x relative to the probe. Probes: a constant input and the mean calibration input; a
    from the projection on the probe or from the input sum alone; the probe read at the same age,
    at half of it or at a tenth of it.
  - Rules: a constant tolerance, the band with E11's rho(t), the band with rho(t) of the block, a
    CUSUM of the residual over the band, and band and CUSUM together, all calibrated on the array
    at t0 to a false-alarm rate of 1 % per inference and group.
  - Decisions on windows of 100 and 1000 inferences by the number of alarms; and the comparison of
    each probe with the one read at half the age.
  - Faults: open bit lines, stuck devices, and stuck bits of the ADC of one data column or of an
    ADC shared by a group, present after the last probe or already at the probe.
  - Accuracy: the same bit-line and ADC faults in every tile of the network, and one at a time at
    the site of each block, with every tile output digitized at 8 bits.

Run from the project root:

    python experiments/E14.1/E14_1_probe_rules.py              (full run)
    python experiments/E14.1/E14_1_probe_rules.py --smoke      (pipeline check)
    python experiments/E14.1/E14_1_probe_rules.py --resume results/E14.1/<runstamp>

Outputs per run: results/E14.1/<runstamp>/{config.json, blocks.csv, fpr.csv, windows.csv,
detection.csv, probe_check.csv, accuracy.csv, sites.csv, coverage.csv, per_image.csv,
primary.csv, records/*.npz}, logs/E14.1/E14.1_<runstamp>.log.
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
from statistics import NormalDist  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
import pcm_drift  # noqa: E402
from pcm_drift import io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E9_measured_statistics import t_grid_of  # noqa: E402
from E10_detection_bound import var_parts  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import bca_p, build_laws  # noqa: E402
from E3_1_backtest_scale import LIB_MODULES, bca_interval  # noqa: E402
from E14_config import INPUT_SHA256, E14Config  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_1_config import (FAULTS, MAIN_RULE, PM_RULES, PROBES, READOUTS, READS, RULES, SITE_FAULTS, STATS,  # noqa: E402
                          TILE_LATE, TILE_VARIANTS, E141Config)

DATA = ROOT / "data" / "E14"
EXP = "E14.1"
NAMES = tuple(r[0] for r in RULES)
PM_IDX = tuple(NAMES.index(n) for n in PM_RULES)


# ---------------------------------------------------------------------------
# datapath
# ---------------------------------------------------------------------------

def codes(y, q, bits):
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return np.clip(np.rint(y / q), lo, hi).astype(np.int32)


def stuck_code(code, b, v):
    """Bit b of an 8-bit two's complement code stuck at v."""
    u = code & 255
    u = (u | (1 << b)) if v else (u & ~(1 << b) & 255)
    return np.where(u > 127, u - 256, u)


def residual(cd, ck, q, m, lam, step_ck):
    """y_ck - lambda sum_j y_j from the codes (n x C, n x K)."""
    n, C = cd.shape
    return ck * (q * step_ck) - lam * q * cd.reshape(n, C // m, m).sum(axis=2)


def cusum_alarms(x, k, h, c=None):
    """Alarms (N x M) of the two-sided CUSUM on the columns of x, limits h (M); with c (M) also at
    |x| > c. Any alarm restarts the column."""
    N, M = x.shape
    sp, sm = np.zeros(M), np.zeros(M)
    al = np.empty((N, M), bool) if c is None else np.abs(x) > c
    for n in range(N):
        xn = x[n]
        np.maximum(sp + xn - k, 0.0, out=sp)
        np.maximum(sm - xn - k, 0.0, out=sm)
        a = al[n]
        if c is None:
            np.logical_or(sp > h, sm > h, out=a)
        else:
            np.logical_or(a, np.logical_or(sp > h, sm > h), out=a)
        if a.any():
            sp[a] = 0.0
            sm[a] = 0.0
    return al


def upper_quantile(x, p):
    """Quantile p of |x|, raised by 1e-9 of itself: the residuals of the codes are multiples of
    q / 16, so values equal to the quantile are common and must not raise an alarm by rounding."""
    return float(np.quantile(np.abs(x), p)) * (1.0 + 1e-9)


def cusum_limit(x, k, target, e, c=None):
    """Smallest h of a two-stage grid at which the pooled alarm rate over the columns of x (N x K)
    is at most target."""
    N, K = x.shape

    def rates(hs):
        cc = None if c is None else np.full(K * len(hs), c)
        return cusum_alarms(np.tile(x, (1, len(hs))), k, np.repeat(hs, K), cc).reshape(N, len(hs), K).mean(axis=(0, 2))

    g = np.geomspace(e.h_grid[0], e.h_grid[1], e.h_grid[2])
    i = int(np.nonzero(rates(g) <= target)[0][0])
    if i == 0:
        return float(g[0])
    f = np.linspace(g[i - 1], g[i], e.h_fine)
    return float(f[int(np.nonzero(rates(f) <= target)[0][0])])


# ---------------------------------------------------------------------------
# arrays
# ---------------------------------------------------------------------------

def array_state(Wb, dev, e14, e9, seq, t_grid):
    """One programmed array (E14's builder) at every time point: conductances without and with one
    read state, read variances, ratio scale."""
    rd, rr = [np.random.default_rng(s) for s in seq.spawn(2)]
    arr = net14.program_block(Wb, dev, e14.g_min, e14.m, e14.c, rd, e9.g_ref)
    st, s0 = [], None
    for t in t_grid:
        Gp, Gn = dev.drifted(arr["gp"], arr["nup"], t), dev.drifted(arr["gn"], arr["nun"], t)
        e_p, e_n = rr.standard_normal((2,) + Gp.shape)
        F = float(dev.read_factor(t))
        gr = float(dev.read(np.array(arr["gr"]), dev.drifted(np.array(arr["gr"]), np.array(arr["nur"]), t), t,
                            rr.standard_normal()))
        s0 = gr if s0 is None else s0
        st.append({"Gp": Gp, "Gn": Gn, "Rp": dev.read(arr["gp"], Gp, t, e_p), "Rn": dev.read(arr["gn"], Gn, t, e_n),
                   "vp": (np.abs(Gp) * dev.q_read(arr["gp"]) * F) ** 2,
                   "vn": (np.abs(Gn) * dev.q_read(arr["gn"]) * F) ** 2, "s": s0 / gr})
    return arr, st


def fault_plan(bi, d, R, K, m, e):
    """Sites of the faults of array (block bi, draw d): group, row and column in the group of the
    single device, cells of the eight devices, polarity of the open line."""
    rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 3, bi, d]))
    g, i1, j1 = int(rng.integers(K)), int(rng.integers(R)), int(rng.integers(m))
    cells = rng.choice(R * m, size=8, replace=False)
    return {"g": g, "i1": i1, "j1": j1, "i8": cells // m, "j8": cells % m, "pol": (bi + d) % 2}


def faulty_columns(name, S, tg, fp, C, m, g_min):
    """Columns that a conductance fault changes: {column: (read, offset, variance)}; column m is the
    checksum column of the group."""
    g, pol = fp["g"], fp["pol"]
    if name in ("data_line_open", "data_pair_open", "checksum_line_open", "checksum_pair_open"):
        j = fp["j1"] if name.startswith("data") else m
        a = g * m + j if j < m else C + g
        kp = 0.0 if (name.endswith("pair_open") or pol == 0) else 1.0
        kn = 0.0 if (name.endswith("pair_open") or pol == 1) else 1.0
        return {j: (kp * S["Rp"][:, a] - kn * S["Rn"][:, a], kp * S["Gp"][:, a] - kn * S["Gn"][:, a],
                    kp * S["vp"][:, a] + kn * S["vn"][:, a])}
    if name == "data_group8_stuck":
        cells = list(zip(fp["i8"], fp["j8"]))
    else:
        cells = [(fp["i1"], fp["j1"] if name == "data_device_stuck" else m)]
    out = {}
    for i, j in cells:
        a = g * m + j if j < m else C + g
        if j not in out:
            out[j] = [S["Rp"][:, a] - S["Rn"][:, a], S["Gp"][:, a] - S["Gn"][:, a], S["vp"][:, a] + S["vn"][:, a]]
        f = float(net14.far(tg[i, a], g_min))
        out[j][0][i] = f - S["Rn"][i, a]
        out[j][1][i] = f - S["Gn"][i, a]
        out[j][2][i] = S["vn"][i, a]
    return {j: tuple(v) for j, v in out.items()}


def analog(X, XX, rd, off, var, trt, z, s):
    """Column outputs of the inputs X, in units of the readout."""
    if trt == "per_time":
        return s * (X @ rd)
    return s * (X @ off + np.sqrt(np.maximum(XX @ var, 0.0)) * z)


# ---------------------------------------------------------------------------
# one block
# ---------------------------------------------------------------------------

def age_list(t_grid):
    """All ages at which an array is read: the time points and half of each (the probe one doubling
    of the age earlier); index of every time point and of its earlier probe (t0 has none)."""
    ages = sorted(set(t_grid) | {t / 2.0 for t in t_grid[1:]})
    return ages, [ages.index(t) for t in t_grid], [ages.index(t / 2.0) if i else 0 for i, t in enumerate(t_grid)]


def block_job(bi, prep, e, e14, e9, t_grid):
    dev = MODELS[e14.model]
    m, lam, g_min = e14.m, e14.c / e14.m, e14.g_min
    Wb = prep[f"W{bi}"].astype(np.float64)
    R, C = Wb.shape
    K = C // m
    Xc_all, Xe_all = prep[f"Xc{bi}"], prep[f"Xe{bi}"]                # draws x inferences x rows, DAC codes
    nT, nF, nR, nS, nO = len(t_grid), len(FAULTS), len(RULES), len(STATS), len(READOUTS)
    ages, i_now, i_half = age_list(t_grid)
    stp = 2.0 ** (e.adc_bits_data - e.adc_bits_ck)
    W100 = e.windows[0]
    nwc, nwe = Xc_all.shape[1] // W100, Xe_all.shape[1] // W100

    # design draws: ADC full scale per readout, probes, spread of the probe differences
    des = [array_state(Wb, dev, e14, e9, np.random.SeedSequence([e.seed_base, 2, bi, d]), ages)[1]
           for d in range(e.draws_design)]
    Xp = Xc_all.reshape(-1, R) / 255.0
    mu = Xp.mean(axis=0)
    top, y_mu, y_one = np.zeros(nO), 0.0, 0.0
    for d, st in enumerate(des):
        Xd = Xc_all[d % e.draws] / 255.0
        for ti in i_now:
            S = st[ti]
            L = S["Rp"] - S["Rn"]
            y = float(np.abs(Xd @ L).max())
            top = np.maximum(top, [y, y * S["s"]])
            if ti == 0:
                y_mu, y_one = max(y_mu, float(np.abs(mu @ L).max())), max(y_one, float(np.abs(L.sum(axis=0)).max()))
    q = top / 2 ** (e.adc_bits_data - 1)
    p_m = np.rint(255.0 * mu * min(1.0 / mu.max(), e.probe_range * top[0] / y_mu)) / 255.0
    p_1 = np.full(R, np.floor(255.0 * min(1.0, e.probe_range * top[0] / y_one)) / 255.0)
    vecs = (p_1, p_m)

    def amps(X):
        a = X.sum(axis=1) / p_m.sum()
        return {"p1": X.sum(axis=1) / p_1.sum(), "pj": (X @ p_m) / (p_m @ p_m), "pm": a, "pm_half": a, "pm_dec": a}

    def digital(X, XX, S, ri, trt, z):
        """Residuals (n x K) and codes of the fault-free array."""
        s = S["s"] if READOUTS[ri] == "ratio" else 1.0
        y = analog(X, XX, S["Rp"] - S["Rn"], S["Gp"] - S["Gn"], S["vp"] + S["vn"], trt, z, s)
        cd, ck = codes(y[:, :C], q[ri], e.adc_bits_data), codes(y[:, C:], q[ri] * stp, e.adc_bits_ck)
        return residual(cd, ck, q[ri], m, lam, stp), cd, ck

    def faulty(X, XX, S, ri, trt, z, cd, ck, tg, fp):
        """Residuals (n x faults) of the faulty group, and whether a code changed."""
        s = S["s"] if READOUTS[ri] == "ratio" else 1.0
        g = fp["g"]
        cg, kg = cd[:, g * m:(g + 1) * m], ck[:, g]
        out, act = np.empty((len(X), nF)), np.zeros((len(X), nF), bool)
        for fi, name in enumerate(FAULTS):
            dck = np.zeros(len(X), np.int32)
            ddt = np.zeros(len(X), np.int32)
            if name.startswith(("adc_", "sadc_")):
                b, v = map(int, name.split("_")[1:])
                sel = slice(fp["j1"], fp["j1"] + 1) if name.startswith("adc_") else slice(0, m)
                dd = stuck_code(cg[:, sel], b, v) - cg[:, sel]
                ddt = dd.sum(axis=1)
                act[:, fi] = (dd != 0).any(axis=1)
            else:
                for j, (rd_, off_, var_) in faulty_columns(name, S, tg, fp, C, m, g_min).items():
                    a = g * m + j if j < m else C + g
                    y = analog(X, XX, rd_, off_, var_, trt, None if z is None else z[:, a], s)
                    if j < m:
                        d_ = codes(y, q[ri], e.adc_bits_data) - cg[:, j]
                        ddt = ddt + d_
                    else:
                        d_ = codes(y, q[ri] * stp, e.adc_bits_ck) - kg
                        dck = dck + d_
                    act[:, fi] |= d_ != 0
            out[:, fi] = (kg + dck) * (q[ri] * stp) - lam * q[ri] * (cg.sum(axis=1) + ddt)
        return out, act

    def probe(vec, S, ri, trt, rng, tg=None, fp=None):
        """Residual of a probe (K), averaged over probe_reads when every read is new; with fp also
        the residual of the faulty group per fault."""
        n = 1 if trt == "per_time" else e.probe_reads
        X = np.repeat(vec[None], n, axis=0)
        z = None if trt == "per_time" else rng.standard_normal((n, C + K))
        r_, cd, ck = digital(X, X * X, S, ri, trt, z)
        if fp is None:
            return r_.mean(axis=0), None
        return r_.mean(axis=0), faulty(X, X * X, S, ri, trt, z, cd, ck, tg, fp)[0].mean(axis=0)

    # spread of the difference of two probes: half the age (comparison and stale term), a tenth of it
    dP = np.zeros((2, len(PROBES), nO, len(READS), nT, e.draws_design, K))
    for d, st in enumerate(des):
        rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 4, bi, d]))
        for vi, ki, ri in np.ndindex(len(PROBES), len(READS), nO):
            now = [probe(vecs[vi], st[i], ri, READS[ki], rng)[0] for i in i_now]
            for ti in range(1, nT):
                dP[0, vi, ri, ki, ti, d] = now[ti] - probe(vecs[vi], st[i_half[ti]], ri, READS[ki], rng)[0]
                dP[1, vi, ri, ki, ti, d] = now[ti] - now[ti - 1]
    dP_sd = np.sqrt((dP ** 2).mean(axis=(-1, -2)))
    del des, dP

    # rho_z(t): E11's per-value tables on the block's weights and calibration inputs
    lv = prep["law_v"]
    kr = prep["law_sig_r"] / prep["law_sig_d"]
    kr = kr / kr[0]
    w3 = Wb.reshape(R, K, m)
    U = np.clip(lam * w3.sum(axis=2), -1.0, 1.0)
    muD = [np.interp(U, lv, h) - lam * np.interp(w3, lv, h).sum(axis=2) for h in prep["law_h"]]
    var = [var_parts(ve, lv, w3, U, lam, 1, False) for ve in prep["law_ve"]]
    s2 = np.zeros((nS, nO, len(READS), nT))
    ap = amps(Xp)
    i_m = PROBES.index("mean")
    for si, sn in enumerate(STATS):
        Z = Xp if sn == "r" else Xp - ap[sn][:, None] * (p_1 if sn == "p1" else p_m)[None]
        a2 = 0.0 if sn == "r" else float((ap[sn] ** 2).mean())
        ZZ = Z * Z
        for ti in range(nT):
            v_ = float(((Z @ muD[ti]) ** 2).mean() + (ZZ @ var[ti]).mean())
            for ri, ro in enumerate(READOUTS):
                s2[si, ri, :, ti] = v_ * (kr[ti] ** 2 if ro == "ratio" else 1.0) \
                    + q[ri] ** 2 * (stp ** 2 + lam ** 2 * m) / 12.0 * (1.0 + a2)
                if sn in ("pm_half", "pm_dec"):
                    s2[si, ri, :, ti] += a2 * dP_sd[int(sn == "pm_dec"), i_m, ri, :, ti] ** 2
    del Xp
    rho = np.sqrt(s2 / s2[..., :1])
    rho_e11 = np.stack([prep["law_base_direct"], prep["law_base_ratio"]])

    sh = (nO, len(READS))
    D = e.draws
    rec = {"cal_w": np.zeros((nR,) + sh + (D, nwc, K), np.uint8), "ev_w": np.zeros((nR,) + sh + (nT, D, nwe, K), np.uint8),
           "ft_w": np.zeros((nF, nR) + sh + (nT, D, nwe), np.uint8),
           "bf_w": np.zeros((nF, len(PM_RULES)) + sh + (nT, D, nwe), np.uint8),
           "act": np.zeros((nF,) + sh + (nT, D), np.int32), "act_al": np.zeros((nF, nR) + sh + (nT, D), np.int32),
           "P": np.zeros((2, len(PROBES)) + sh + (nT, D, K)), "Pf": np.zeros((nF, len(PROBES)) + sh + (nT, D)),
           "dP_sd": dP_sd,
           "theta0": np.zeros((nR, 2) + sh + (D,)), "s0": np.zeros((nS,) + sh + (D,)),
           "clip": np.zeros(sh + (nT, D)), "sd": np.zeros((nS,) + sh + (nT, D)), "rho": rho, "q": q, "p_m": p_m,
           "p_1": p_1, "group": np.zeros(D, np.int32), "inputs": np.zeros((D, 3))}

    def windows(al):
        return al.reshape((al.shape[0] // W100, W100) + al.shape[1:]).sum(axis=1).astype(np.uint8)

    for d in range(D):
        Xc, Xe = Xc_all[d] / 255.0, Xe_all[d] / 255.0
        XXc, XXe = Xc * Xc, Xe * Xe
        ac, ae = amps(Xc), amps(Xe)
        rec["inputs"][d] = ((Xe == 0).mean(), np.sqrt(XXe.sum(axis=1) / (R / 3.0)).mean(),
                            np.corrcoef(Xe[:-1].ravel(), Xe[1:].ravel())[0, 1])
        arr, st = array_state(Wb, dev, e14, e9, np.random.SeedSequence([e.seed_base, 1, bi, d]), ages)
        rz, rp = [np.random.default_rng(s) for s in np.random.SeedSequence([e.seed_base, 5, bi, d]).spawn(2)]
        fp = fault_plan(bi, d, R, K, m, e)
        rec["group"][d] = fp["g"]
        tg = arr["gt_p"]
        own = np.concatenate([np.arange(K), np.full(nF, fp["g"])])      # group of every stream
        nM = K + nF
        for ki, trt in enumerate(READS):
            Ze, Zb = np.empty((nO, nT, nS, len(Xe), nM)), np.empty((nO, nT, len(Xe), nF))
            Zc = np.empty((nO, nS, len(Xc), K))
            Act = np.empty((nO, nT, len(Xe), nF), bool)
            last = {}
            for ti in range(nT):
                S, Sh = st[i_now[ti]], st[i_half[ti]]
                zc = rz.standard_normal((len(Xc), C + K)) if (trt == "per_inference" and ti == 0) else None
                ze = rz.standard_normal((len(Xe), C + K)) if trt == "per_inference" else None
                for ri in range(nO):
                    for vi, vec in enumerate(vecs):
                        P_, Pf_ = probe(vec, S, ri, trt, rp, tg, fp)
                        rec["P"][0, vi, ri, ki, ti, d], rec["Pf"][:, vi, ri, ki, ti, d] = P_, Pf_
                        rec["P"][1, vi, ri, ki, ti, d] = probe(vec, Sh, ri, trt, rp)[0] if ti else P_
                    P1, Pm = rec["P"][0, 0, ri, ki, ti, d], rec["P"][0, i_m, ri, ki, ti, d]
                    use = {"p1": P1, "pj": Pm, "pm": Pm, "pm_half": rec["P"][1, i_m, ri, ki, ti, d],
                           "pm_dec": last.get(ri, Pm)}
                    last[ri] = Pm
                    r_, cd, ck = digital(Xe, XXe, S, ri, trt, ze)
                    rf, Act[ri, ti] = faulty(Xe, XXe, S, ri, trt, ze, cd, ck, tg, fp)
                    rec["clip"][ri, ki, ti, d] = float(((cd == -128) | (cd == 127)).mean())
                    rec["act"][:, ri, ki, ti, d] = Act[ri, ti].sum(axis=0)
                    base = np.concatenate([r_, rf], axis=1)
                    for si, sn in enumerate(STATS):
                        Ze[ri, ti, si] = base if sn == "r" else base - ae[sn][:, None] * use[sn][own][None]
                        rec["sd"][si, ri, ki, ti, d] = math.sqrt((Ze[ri, ti, si][:, :K] ** 2).mean())
                    Zb[ri, ti] = rf - ae["pm"][:, None] * rec["Pf"][:, i_m, ri, ki, ti, d][None]
                    if ti == 0:
                        rc = digital(Xc, XXc, S, ri, trt, zc)[0]
                        for si, sn in enumerate(STATS):
                            Zc[ri, si] = rc if sn == "r" else rc - ac[sn][:, None] * use[sn][None]
            for ri in range(nO):
                s0 = np.sqrt((Zc[ri] ** 2).mean(axis=(1, 2)))
                rec["s0"][:, ri, ki, d] = s0
                cu_x, cu_h, cu_c, cu_at, n_col = [], [], [], {}, 0
                for ui, (name, sn, kind) in enumerate(RULES):
                    si = STATS.index(sn)
                    xc = Zc[ri, si] / s0[si]
                    th = c_ = np.inf
                    if kind in ("cusum", "comb"):
                        if kind == "comb":
                            c_ = upper_quantile(xc, 1.0 - e.fpr0 / 2.0)
                        th = cusum_limit(xc, e.cusum_k, e.fpr0, e, None if kind == "cusum" else c_)
                        al_c = cusum_alarms(xc, e.cusum_k, np.full(K, th), None if kind == "cusum" else np.full(K, c_))
                    else:
                        th = upper_quantile(xc, 1.0 - e.fpr0)
                        al_c = np.abs(xc) > th
                    rec["theta0"][ui, :, ri, ki, d] = th, c_
                    rec["cal_w"][ui, ri, ki, d] = windows(al_c)
                    for ti in range(nT):
                        f_t = {"const": 1.0, "band": rho_e11[ri, ti]}.get(kind, rho[si, ri, ki, ti])
                        x = Ze[ri, ti, si] / (s0[si] * f_t)
                        xb = Zb[ri, ti] / (s0[si] * f_t) if name in PM_RULES else None
                        if kind in ("cusum", "comb"):
                            n_ = nM + (0 if xb is None else nF)
                            cu_at[(ui, ti)] = (n_col, xb is not None)
                            n_col += n_
                            cu_x += [x] if xb is None else [x, xb]
                            cu_h.append(np.full(n_, th))
                            cu_c.append(np.full(n_, c_))
                            continue
                        store(rec, (ui, ri, ki, ti, d), windows, np.abs(x) > th,
                              None if xb is None else np.abs(xb) > th, Act[ri, ti], K)
                al_all = cusum_alarms(np.concatenate(cu_x, axis=1), e.cusum_k, np.concatenate(cu_h), np.concatenate(cu_c))
                for (ui, ti), (o, both) in cu_at.items():
                    store(rec, (ui, ri, ki, ti, d), windows, al_all[:, o:o + nM],
                          al_all[:, o + nM:o + nM + nF] if both else None, Act[ri, ti], K)
    return rec


def store(rec, ix, windows, al, alb, act, K):
    """Alarms per window of the fault-free groups and of the faulty group per fault."""
    ui, ri, ki, ti, d = ix
    w = windows(al)
    rec["ev_w"][ui, ri, ki, ti, d] = w[:, :K]
    rec["ft_w"][:, ui, ri, ki, ti, d] = w[:, K:].T
    rec["act_al"][:, ui, ri, ki, ti, d] = (al[:, K:] & act).sum(axis=0)
    if alb is not None:
        rec["bf_w"][:, PM_IDX.index(ui), ri, ki, ti, d] = windows(alb).T


# ---------------------------------------------------------------------------
# accuracy through digitized tiles
# ---------------------------------------------------------------------------

class TiledNet:
    """The network with every 128 x 128 tile output digitized at 8 bits. The effective weights
    follow E14 (devices of seed and layer, one read per age, drift compensation per layer from the
    summed current); the ADC full scale of a tile is its largest output over n_range_img
    calibration images at t0."""

    def __init__(self, prep, e, e14, seed):
        self.e, self.e14 = e, e14
        self.W, self.T, self.R = net14.load_inputs(e.network)
        self.specs = net14.layer_specs(self.W)
        M0 = {n: net14.as_matrix(self.W[sp[0]]) for n, sp in self.specs.items()}
        self.cal_idx, _, self.acc_idx = net14.splits(e14, len(self.T["y"]))
        self.aq = {n: float(a) for n, a in zip(self.specs, prep["aq"])}
        self.dev = MODELS[e14.model]
        self.seed, self.tot0 = seed, {}
        self.state = {}
        for li, n in enumerate(self.specs):
            s_l = net14.mapping_scale(M0[n].astype(np.float64))
            V = np.clip(M0[n].astype(np.float64) / s_l, -1.0, 1.0)
            tp, tn = e14.g_min + (1.0 - e14.g_min) * np.maximum(V, 0.0), e14.g_min + (1.0 - e14.g_min) * np.maximum(-V, 0.0)
            rng = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 9, seed, li]))
            xi = rng.standard_normal((4,) + V.shape)
            self.state[n] = (self.dev.program(tp, xi[0]), self.dev.program(tn, xi[1]), self.dev.drift_nu(tp, xi[2]),
                             self.dev.drift_nu(tn, xi[3]), s_l)
        self.set_age(0, 1.0)
        self.q, self.dig = {}, False
        self.top = {n: np.zeros((math.ceil(sp[4] / 128), math.ceil(sp[5] / 128))) for n, sp in self.specs.items()}
        idx = self.cal_idx[:e.n_range_img]
        for i in range(0, len(idx), e14.batch):
            self.forward(net14.images(self.T, self.R, idx[i:i + e14.batch]))
        self.q = {n: np.repeat(v / 2 ** (e.adc_bits_data - 1), 128, axis=1)[:, :self.specs[n][5]].astype(np.float32)
                  for n, v in self.top.items()}
        self.dig = True

    def set_age(self, ti, t):
        """Effective positive and negative parts of every layer at age index ti of E14's grid."""
        self.Mp, self.Mn = {}, {}
        for li, n in enumerate(self.specs):
            gp, gn, nup, nun, s_l = self.state[n]
            rr = np.random.default_rng(np.random.SeedSequence([self.e14.seed_base, 12, self.seed, li, ti]))
            e_p, e_n = rr.standard_normal((2,) + gp.shape)
            Gp, Gn = self.dev.read(gp, self.dev.drifted(gp, nup, t), t, e_p), self.dev.read(gn, self.dev.drifted(gn, nun, t), t, e_n)
            tot = float((Gp + Gn).sum())
            self.tot0.setdefault(n, tot)
            f = self.tot0[n] / tot * s_l / (1.0 - self.e14.g_min)
            self.Mp[n], self.Mn[n] = (Gp * f).astype(np.float32), (Gn * f).astype(np.float32)
        self.M = {n: self.Mp[n] - self.Mn[n] for n in self.specs}

    def columns(self, name, inp):
        inp = net14.quant(inp, self.aq[name], self.e14.dac_bits, name == "conv1")
        if name == "linear":
            return inp, 1, 1
        _, k, s, pad, _, _ = self.specs[name]
        return net14.im2col(inp, k, s, pad)

    def digitized(self, y, q):
        np.divide(y, q, out=y)
        np.rint(y, out=y)
        np.clip(y, -128.0, 127.0, out=y)
        return np.multiply(y, q, out=y)

    def layer(self, name, inp, faults=()):
        """Output of a mapped layer before batch normalization. faults: (row tile, column, fault,
        polarity)."""
        col, ho, wo = self.columns(name, inp)
        M = self.M[name]
        out = np.zeros((col.shape[0], M.shape[1]), np.float32)
        for a, ra in enumerate(range(0, M.shape[0], 128)):
            y = col[:, ra:ra + 128] @ M[ra:ra + 128]
            if not self.dig:
                for b in range(self.top[name].shape[1]):
                    self.top[name][a, b] = max(self.top[name][a, b], float(np.abs(y[:, b * 128:(b + 1) * 128]).max()))
                out += y
                continue
            extra = [(j, self.delta(name, col, a, j, f, pol)) for a_, j, f, pol in faults if a_ == a]
            out += self.digitized(y, self.q[name][a])
            for j, dy in extra:
                out[:, j] += dy
        return self.shape(name, out, ho, wo)

    def shape(self, name, out, ho, wo):
        if name == "linear":
            return out + self.W["linear.bias"]
        return out.reshape(-1, ho, wo, out.shape[1]).transpose(0, 3, 1, 2)

    def delta(self, name, col, a, j, fault, pol):
        """Change of the output of column j of row tile a under a fault."""
        ra = a * 128
        X, q = col[:, ra:ra + 128], self.q[name][a, j]
        code = np.clip(np.rint((X @ self.M[name][ra:ra + 128, j]) / q), -128, 127).astype(np.int32)
        if fault == "data_line_open":
            keep = -self.Mn[name][ra:ra + 128, j] if pol == 0 else self.Mp[name][ra:ra + 128, j]
            new = np.clip(np.rint((X @ keep) / q), -128, 127).astype(np.int32)
        else:
            b, v = map(int, fault.split("_")[1:])
            new = stuck_code(code, b, v)
        return ((new - code) * q).astype(np.float32)

    def bn(self, x, p):
        return net14.bn(x, self.W, p)

    def res_block(self, p, x, faults, keep=None, given=None):
        """One residual block; keep stores the layer outputs, given replaces outputs already known."""
        given = given or {}
        o1 = given.get("conv1")
        if o1 is None and "conv2" not in given:
            o1 = self.layer(p + ".conv1", x, faults.get(p + ".conv1", ()))
        o2 = given.get("conv2")
        if o2 is None:
            o2 = self.layer(p + ".conv2", np.maximum(self.bn(o1, p + ".bn1"), 0), faults.get(p + ".conv2", ()))
        sc = None
        if (p + ".shortcut") in self.specs:
            sc = given.get("shortcut")
            if sc is None:
                sc = self.layer(p + ".shortcut", x, faults.get(p + ".shortcut", ()))
        if keep is not None:
            keep[p] = {"x": x, "conv1": o1, "conv2": o2, "shortcut": sc}
        o = self.bn(o2, p + ".bn2")
        return np.maximum(o + (x if sc is None else self.bn(sc, p + ".shortcut.1")), 0)

    BLOCKS = tuple(f"layer{li}.{b}" for li in (1, 2, 3, 4) for b in (0, 1))

    def forward(self, x, faults=None, keep=None):
        faults = faults or {}
        x = np.maximum(self.bn(self.layer("conv1", x, faults.get("conv1", ())), "bn1"), 0)
        for p in self.BLOCKS:
            x = self.res_block(p, x, faults, keep)
        return self.layer("linear", x.mean(axis=(2, 3)), faults.get("linear", ()))

    def from_layer(self, name, fault, keep):
        """Logits with one fault in layer name, from the stored outputs of the fault-free pass."""
        p, l_ = name.rsplit(".", 1)
        K_ = keep[p]
        inp = K_["x"] if l_ != "conv2" else np.maximum(self.bn(K_["conv1"], p + ".bn1"), 0)
        col, ho, wo = self.columns(name, inp)
        a, j, f, pol = fault
        o = K_[l_].copy()
        o[:, j] += self.delta(name, col, a, j, f, pol).reshape(-1, ho, wo)
        given = {"conv1": {"conv1": o, "shortcut": K_["shortcut"]},
                 "conv2": {"conv2": o, "shortcut": K_["shortcut"]},
                 "shortcut": {"conv2": K_["conv2"], "shortcut": o}}[l_]
        given = {k_: v_ for k_, v_ in given.items() if v_ is not None}
        x = self.res_block(p, K_["x"], {}, None, given)
        for p2 in self.BLOCKS[self.BLOCKS.index(p) + 1:]:
            x = self.res_block(p2, x, {})
        return self.layer("linear", x.mean(axis=(2, 3)))


def tile_faults(net, fault, e14):
    """One fault in every tile of every layer, at E14's column sites; polarity alternates."""
    out = {}
    for li, (n, sp) in enumerate(net.specs.items()):
        sites = net14.acc_sites(sp[4], sp[5], net.seed, li, e14)["column"]
        out[n] = [(ra // 128, j, fault, k % 2) for k, (ra, rb, j) in enumerate(sites)]
    return out


def tile_job(seed, ti, prep, e, e14):
    net = TiledNet(prep, e, e14, seed)
    if ti > 0:
        net.set_age(e14.acc_t.index(e.acc_t[ti]), e.acc_t[ti])
    idx = net.acc_idx[:e.n_acc_img]
    out = {}
    for v in (TILE_VARIANTS if ti == 0 else TILE_LATE):
        fl = None if v == "none" else tile_faults(net, v, e14)
        out[v] = np.concatenate([net.forward(net14.images(net.T, net.R, idx[i:i + e14.batch]), fl).argmax(axis=1)
                                 for i in range(0, len(idx), e14.batch)]).astype(np.int8)
    return out


def site_of(blocks, bi, e, e14):
    """Row tile, column, layer and polarity of the site of block bi (its first device draw)."""
    n_, r0, c0, cb = blocks[bi]
    fp = fault_plan(bi, 0, 128, cb // e14.m, e14.m, e)
    return n_, r0 // 128, c0 + fp["g"] * e14.m + fp["j1"], fp["pol"]


def site_job(batch, prep, blocks, e, e14):
    net = TiledNet(prep, e, e14, 0)
    idx = net.acc_idx[:e.n_site_img][batch * e14.batch:(batch + 1) * e14.batch]
    keep = {}
    x = net14.images(net.T, net.R, idx)
    ref = net.forward(x, None, keep).argmax(axis=1).astype(np.int8)
    pred = np.zeros((len(blocks), len(SITE_FAULTS), len(idx)), np.int8)
    for bi in range(len(blocks)):
        n_, a, j, pol = site_of(blocks, bi, e, e14)
        for fi, f in enumerate(SITE_FAULTS):
            pred[bi, fi] = net.from_layer(n_, (a, j, f, pol), keep).argmax(axis=1)
    # the resumed pass equals a full pass for the last site
    full = net.forward(x, {n_: [(a, j, SITE_FAULTS[-1], pol)]}).argmax(axis=1)
    return {"ref": ref, "pred": pred, "resume_equal": np.array(bool(np.array_equal(full, pred[-1, -1])))}


# ---------------------------------------------------------------------------
# inputs of the jobs
# ---------------------------------------------------------------------------

def runs(seq, draws, plan, n_img, ho, wo):
    """(image, output row, output column) of runs of consecutive output positions, in raster order
    and on into the next image; the runs start at random positions."""
    f = np.random.default_rng(seq).integers(0, n_img * ho * wo - plan[1] + 1, (draws * plan[0], 1)) + np.arange(plan[1])
    f = f.ravel()
    return np.stack([f // (ho * wo), (f // wo) % ho, f % wo], axis=1)


def prepare(e, e14, e9, e11, t_grid, smoke):
    """Blocks, their normalized weights, DAC codes of the calibration and evaluation inputs of every
    array, E11's laws."""
    W, T, R = net14.load_inputs(e.network)
    specs = net14.layer_specs(W)
    M0 = {n: net14.as_matrix(W[sp[0]]) for n, sp in specs.items()}
    cal_idx, ev_idx, _ = net14.splits(e14, len(T["y"]))
    aq = net14.dac_scales(W, M0, specs, T, R, cal_idx, e14)
    blocks = net14.choose_blocks(specs, e14)
    hw = net14.output_sizes(W, M0, specs, T, R, cal_idx)
    out = {"aq": np.array([aq[n] for n in specs])}
    for k_, part, idx, plan in ((6, "Xc", cal_idx, e.cal_runs), (7, "Xe", ev_idx, e.eval_runs)):
        pos = [runs(np.random.SeedSequence([e.seed_base, k_, bi]), e.draws, plan, len(idx), *hw[b[0]])
               for bi, b in enumerate(blocks)]
        X = net14.block_inputs(W, M0, specs, T, R, idx, blocks, pos, aq, e14)
        for bi, x in enumerate(X):
            out[f"{part}{bi}"] = x.reshape(e.draws, plan[0] * plan[1], -1)
    for bi, (n_, r0, c0, cb) in enumerate(blocks):
        Wm = M0[n_].astype(np.float64)
        out[f"W{bi}"] = (Wm / net14.mapping_scale(Wm))[r0:r0 + 128, c0:c0 + cb]
    if smoke:
        e9 = dataclasses.replace(e9, law_rows=40_000)
        e11 = dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
    lw = build_laws(0, E11_VARIANTS[0], e9, e11, t_grid)
    out.update({"law_v": lw["v"], "law_h": np.stack(lw["h"]), "law_ve": np.stack(lw["ve"]),
                "law_sig_d": np.asarray(lw["sig_d"], float), "law_sig_r": np.asarray(lw["sig_r"], float),
                "law_base_direct": np.asarray(lw["base"][("band_direct", "per_time")], float),
                "law_base_ratio": np.asarray(lw["base"][("band_ratio", "per_time")], float)})
    meta = {"blocks": blocks, "hw": {n: list(v) for n, v in hw.items()},
            "specs": {n: list(sp[1:]) for n, sp in specs.items()}}
    return out, meta


def worker(arg):
    job, e, e14, t_grid, run_dir = arg
    tag = "_".join(map(str, job))
    part = Path(run_dir) / "partial" / f"{tag}.done"
    if part.exists():
        return tag, "kept", 0.0
    t0 = time.perf_counter()
    prep = np.load(Path(run_dir) / "partial" / "prep.npz")
    blocks = json.loads((Path(run_dir) / "partial" / "prep.json").read_text(encoding="utf-8"))["blocks"]
    if job[0] == "block":
        out = block_job(job[1], prep, e, e14, E9Config(), t_grid)
    elif job[0] == "tile":
        out = tile_job(job[1], job[2], prep, e, e14)
    else:
        out = site_job(job[1], prep, blocks, e, e14)
    tmp = Path(run_dir) / "records" / f"{tag}.tmp.npz"
    np.savez_compressed(tmp, **out)
    tmp.replace(Path(run_dir) / "records" / f"{tag}.npz")
    part.write_text("done\n", encoding="utf-8")
    return tag, "done", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def smallest_k(hist, alpha):
    """Smallest count k with P(count >= k) <= alpha; hist (..., bins)."""
    tail = np.cumsum(hist[..., ::-1], axis=-1)[..., ::-1] / hist.sum(axis=-1, keepdims=True)
    ok = tail <= alpha
    return np.where(ok.any(axis=-1), ok.argmax(axis=-1), hist.shape[-1])


def long_windows(w, r, axis):
    """Counts of windows r times as long."""
    n = w.shape[axis] // r
    w = np.take(w, range(n * r), axis=axis)
    return w.reshape(w.shape[:axis] + (n, r) + w.shape[axis + 1:]).sum(axis=axis + 1, dtype=np.int64)


def tables(run_dir, e, e14, t_grid, jobs):
    meta = json.loads((run_dir / "partial" / "prep.json").read_text(encoding="utf-8"))
    blocks, specs, hw = meta["blocks"], meta["specs"], meta["hw"]
    nb, nT, nR, nF = len(blocks), len(t_grid), len(RULES), len(FAULTS)
    names = list(NAMES)
    sh = (len(READOUTS), len(READS))
    rec = lambda bi: np.load(run_dir / "records" / f"block_{bi}.npz")  # noqa: E731
    idx = np.random.default_rng(np.random.SeedSequence([e.seed_base, 11])).integers(0, nb, (e.n_boot, nb))
    ci = lambda num, den: net14.ratio_ci(np.asarray(num, float), np.asarray(den, float), idx, e)  # noqa: E731
    nW = len(e.windows)
    mult = [w // e.windows[0] for w in e.windows]
    h_cal = [np.zeros((nR,) + sh + (w + 1,), np.int64) for w in e.windows]
    h_ev = [np.zeros((nb, nR) + sh + (nT, w + 1), np.int32) for w in e.windows]
    fa = np.zeros((nb, nR) + sh + (nT,))
    den = np.zeros(nb)
    rows_b = []
    for bi in range(nb):
        Z = rec(bi)
        ev, cal = Z["ev_w"], Z["cal_w"]
        fa[bi] = ev.sum(axis=(-1, -2, -3), dtype=np.int64)
        den[bi] = ev[0, 0, 0, 0].size * e.windows[0]
        for wi, r in enumerate(mult):
            c_, v_ = long_windows(cal, r, 4), long_windows(ev, r, 5)
            for ix in np.ndindex(c_.shape[:3]):
                h_cal[wi][ix] += np.bincount(c_[ix].ravel(), minlength=e.windows[wi] + 1)
            for ix in np.ndindex(v_.shape[:4]):
                h_ev[wi][(bi,) + ix] = np.bincount(v_[ix].ravel(), minlength=e.windows[wi] + 1)
        n_, r0, c0, cb = blocks[bi]
        a_ = Z["inputs"].mean(axis=0)
        rows_b.append({"block": bi, "layer": n_, "row0": r0, "col0": c0, "cols": cb, "groups": cb // e14.m,
                       "input_zero_share": float(a_[0]), "nx_mean": float(a_[1]), "input_lag1": float(a_[2]),
                       "adc_step_direct": float(Z["q"][0]), "adc_step_ratio": float(Z["q"][1]),
                       "probe_max": float(Z["p_m"].max()), "probe_ones_level": float(Z["p_1"][0]),
                       "clip_share_max": float(Z["clip"].max()),
                       **{f"rho_{sn}_{ro}_last": float(Z["rho"][si, ri, 0, -1]) for si, sn in enumerate(STATS[:4])
                          for ri, ro in enumerate(READOUTS)},
                       **{f"rms0_{sn}": float(Z["sd"][si, 0, 0, 0].mean()) for si, sn in enumerate(STATS[:4])},
                       **{f"limit_{n}": float(np.median(Z["theta0"][ui, 0, 0, 0])) for ui, n in enumerate(NAMES)}})
    k_fix = np.stack([smallest_k(h, e.alpha_window) for h in h_cal])                       # n, rule, ro, trt
    k_mat = np.stack([smallest_k(h.sum(axis=0, dtype=np.int64), e.alpha_window) for h in h_ev])   # n, rule, ro, trt, t
    rows_f, rows_w, boots = [], [], {}
    for ui, ri, ki, ti in np.ndindex(nR, *sh, nT):
        est, lo, hi, plo, phi, bt, jk = ci(fa[:, ui, ri, ki, ti], den)
        boots[("fpr", ui, ri, ki, ti)] = (est, bt, jk)
        per = fa[:, ui, ri, ki, ti] / den
        base = {"rule": names[ui], "readout": READOUTS[ri], "read": READS[ki], "t_rel": t_grid[ti]}
        rows_f.append({**base, "fpr": est, "fpr_lo": lo, "fpr_hi": hi, "fpr_pct_lo": plo, "fpr_pct_hi": phi,
                       "block_p50": float(np.median(per)), "block_p90": float(np.quantile(per, 0.9)),
                       "block_max": float(per.max()), "blocks_above_budget": int((per > e.fpr_budget_ucb).sum()),
                       "blocks": nb})
        for wi, w in enumerate(e.windows):
            H = h_ev[wi][:, ui, ri, ki, ti]
            kf, km = int(k_fix[wi, ui, ri, ki]), int(k_mat[wi, ui, ri, ki, ti])
            f_, flo, fhi, *_ = ci(H[:, kf:].sum(axis=1), H.sum(axis=1))
            rows_w.append({**base, "n": w, "k_fixed": kf, "window_fpr_fixed": f_, "window_fpr_fixed_lo": flo,
                           "window_fpr_fixed_hi": fhi, "k_matched": km,
                           "window_fpr_matched": float(H[:, km:].sum() / H.sum()), "windows": int(H.sum())})
    # detection: per block the windows with at least k alarms
    nPM = len(PM_RULES)
    pw = np.zeros((nb, nW, 2, nF, nR) + sh + (nT,))
    pb = np.zeros((nb, nW, 2, nF, nPM) + sh + (nT,))
    dw = np.zeros((nb, nW))
    al, alb = np.zeros((nb, nF, nR) + sh + (nT,)), np.zeros((nb, nF, nPM) + sh + (nT,))
    act, act_al = np.zeros((nb, nF) + sh + (nT,)), np.zeros((nb, nF, nR) + sh + (nT,))
    pc = np.zeros((nb, nF + 1, len(PROBES)) + sh + (nT,))
    pc_den = np.zeros((nb, nF + 1))
    z_p = float(-NormalDist().inv_cdf(e.probe_alpha / 2.0))
    n_inf = np.zeros(nb)
    for bi in range(nb):
        Z = rec(bi)
        ft, bf = Z["ft_w"], Z["bf_w"]
        n_inf[bi] = ft.shape[-1] * ft.shape[-2] * e.windows[0]
        al[bi], alb[bi] = ft.sum(axis=(-1, -2), dtype=np.int64), bf.sum(axis=(-1, -2), dtype=np.int64)
        act[bi], act_al[bi] = Z["act"].sum(axis=-1), Z["act_al"].sum(axis=-1)
        for wi, r in enumerate(mult):
            f_, b_ = long_windows(ft, r, 6), long_windows(bf, r, 6)
            dw[bi, wi] = f_.shape[-1] * f_.shape[-2]
            for mi in range(2):
                k_ = k_fix[wi][..., None] * np.ones(nT, int) if mi == 0 else k_mat[wi]
                pw[bi, wi, mi] = (f_ >= k_[None, ..., None, None]).sum(axis=(-1, -2))
                pb[bi, wi, mi] = (b_ >= k_[list(PM_IDX)][None, ..., None, None]).sum(axis=(-1, -2))
        P, Pf, g, lim = Z["P"], Z["Pf"], Z["group"], z_p * Z["dP_sd"][0]
        pc[bi, 0] = (np.abs(P[0] - P[1]) > lim[..., None, None]).sum(axis=(-1, -2))
        half = np.stack([P[1][..., d, g[d]] for d in range(e.draws)], axis=-1)
        pc[bi, 1:] = (np.abs(Pf - half[None]) > lim[None, ..., None]).sum(axis=-1)
        pc_den[bi, 0], pc_den[bi, 1:] = P[0, 0, 0, 0, 0].size, e.draws
    rows_d = []
    for state in ("after_probe", "before_probe"):
        rl = range(nR) if state == "after_probe" else range(nPM)
        for fi, ui, ri, ki, ti in ((a, b, c, d, t) for a in range(nF) for b in rl for c in range(sh[0])
                                   for d in range(sh[1]) for t in range(nT)):
            A, PW = (al, pw) if state == "after_probe" else (alb, pb)
            r = {"fault": FAULTS[fi], "state": state, "rule": names[ui] if state == "after_probe" else PM_RULES[ui],
                 "readout": READOUTS[ri], "read": READS[ki], "t_rel": t_grid[ti]}
            r["p1"] = float(A[:, fi, ui, ri, ki, ti].sum() / n_inf.sum())
            r["active"] = float(act[:, fi, ri, ki, ti].sum() / n_inf.sum())
            r["p1_active"] = (float(act_al[:, fi, ui, ri, ki, ti].sum() / max(act[:, fi, ri, ki, ti].sum(), 1.0))
                              if state == "after_probe" else "")
            for wi, w in enumerate(e.windows):
                for mi, mn in enumerate(("fixed", "matched")):
                    v, lo, hi, _, _, bt, jk = ci(PW[:, wi, mi, fi, ui, ri, ki, ti], dw[:, wi])
                    r[f"power_{mn}_{w}"], r[f"power_{mn}_{w}_lo"], r[f"power_{mn}_{w}_hi"] = v, lo, hi
                    if state == "after_probe" and mn == "matched":
                        boots[("pw", fi, ui, ri, ki, ti, w)] = (v, bt, jk)
            rows_d.append(r)
    rows_p = []
    for fi, vi, ri, ki, ti in np.ndindex(nF + 1, len(PROBES), *sh, nT):
        if ti == 0:
            continue
        v, lo, hi, *_ = ci(pc[:, fi, vi, ri, ki, ti], pc_den[:, fi])
        rows_p.append({"fault": "none" if fi == 0 else FAULTS[fi - 1], "probe": PROBES[vi], "readout": READOUTS[ri],
                       "read": READS[ki], "t_rel": t_grid[ti], "rate": v, "rate_lo": lo, "rate_hi": hi,
                       "block_max": float((pc[:, fi, vi, ri, ki, ti] / pc_den[:, fi]).max())})
    # accuracy, one fault in every tile
    T = np.load(DATA / "test_set.npz")
    _, _, acc_idx = net14.splits(e14, len(T["y"]))
    y = T["y"][acc_idx[:e.n_acc_img]]
    ncol = len(y)
    idx_i = np.random.default_rng(np.random.SeedSequence([e.seed_base, 13])).integers(0, ncol, (e.n_boot, ncol))
    rows_a = []
    for ti, t in enumerate(e.acc_t):
        D = {s: np.load(run_dir / "records" / f"tile_{s}_{ti}.npz") for s in e.acc_seeds}
        for v in (TILE_VARIANTS if ti == 0 else TILE_LATE):
            ok = np.stack([D[s][v] == y for s in e.acc_seeds]).astype(float)
            ref = np.stack([D[s]["none"] == y for s in e.acc_seeds]).astype(float)
            diff = (ref - ok).mean(axis=0)
            est, bt = float(diff.mean()), diff[idx_i].mean(axis=1)
            jk = (diff.sum() - diff) / (ncol - 1)
            lo, hi = bca_interval(bt, est, [jk], e.level) if v != "none" else (0.0, 0.0)
            rows_a.append({"variant": v, "t_rel": t, "seeds": len(e.acc_seeds), "images": ncol,
                           "accuracy": float(ok.mean()), "accuracy_min": float(ok.mean(axis=1).min()),
                           "accuracy_max": float(ok.mean(axis=1).max()), "loss": est, "loss_lo": lo, "loss_hi": hi})
    # accuracy, one fault in the network, with the detection of the same fault on the same block
    S = [np.load(run_dir / "records" / f"site_{b}.npz") for b in range(max(1, e.n_site_img // e14.batch))]
    ref = np.concatenate([s["ref"] for s in S])
    pred = np.concatenate([s["pred"] for s in S], axis=2)
    ys = y[:len(ref)]
    tp = t_grid.index(e.t_primary) if e.t_primary in t_grid else nT - 1
    show = [names.index(n) for n in ("const_t0", "band", "bandw_pm_half", "cusum_pm_half", MAIN_RULE)]
    rows_s, cov = [], {}
    for bi in range(nb):
        for si, f in enumerate(SITE_FAULTS):
            fi = FAULTS.index(f)
            loss = (int((ref == ys).sum()) - int((pred[bi, si] == ys).sum())) / len(ys)
            r = {"block": bi, "layer": blocks[bi][0], "fault": f, "loss": loss,
                 "changed": float((pred[bi, si] != ref).mean()), "active": float(act[bi, fi, 0, 0, tp] / n_inf[bi]),
                 **{f"probe_{v}": float(pc[bi, fi + 1, vi, 0, 0, tp] / pc_den[bi, fi + 1]) for vi, v in enumerate(PROBES)}}
            for ui in show:
                for wi, w in enumerate(e.windows):
                    r[f"{names[ui]}_{w}"] = float(pw[bi, wi, 1, fi, ui, 0, 0, tp] / dw[bi, wi])
            rows_s.append(r)
    rows_c = []
    groups = {"all": SITE_FAULTS, "data_line_open": ("data_line_open",), "adc": SITE_FAULTS[1:]}
    for gname, fs in groups.items():
        sel = [r for r in rows_s if r["fault"] in fs]
        hs = [r for r in sel if r["loss"] > e.harm + 1e-12]
        wsum = sum(max(r["loss"], 0.0) for r in sel)
        for col in [f"{names[ui]}_{w}" for ui in show for w in e.windows] + [f"probe_{v}" for v in PROBES]:
            rows_c.append({"faults": gname, "rule": col, "sites": len(sel), "harmful": len(hs),
                           "harmful_power_mean": float(np.mean([r[col] for r in hs])) if hs else "",
                           "harmful_power_90": float(np.mean([r[col] >= 0.9 for r in hs])) if hs else "",
                           "loss_weighted_power": float(sum(max(r["loss"], 0.0) * r[col] for r in sel) / wsum) if wsum > 0 else "",
                           "all_power_mean": float(np.mean([r[col] for r in sel]))})
            cov[(gname, col)] = rows_c[-1]
    # load of the network: checks, alarms and window decisions per image
    lay_of = [b[0] for b in blocks]
    checks = {}
    for n, (k, s_, pad, rows_, cols_) in specs.items():
        pos = hw[n][0] * hw[n][1] if n in hw else 1
        checks[n] = math.ceil(rows_ / 128) * math.ceil(cols_ / e14.m) * pos
    total = sum(checks.values())
    rows_i = []
    for ui, ri, ki, ti in np.ndindex(nR, *sh, nT):
        per_l = {}
        for n in dict.fromkeys(lay_of):
            sel = [bi for bi in range(nb) if lay_of[bi] == n]
            H = h_ev[0][sel][:, ui, ri, ki, ti]
            per_l[n] = (fa[sel, ui, ri, ki, ti].sum() / den[sel].sum(), H[:, int(k_fix[0, ui, ri, ki]):].sum() / H.sum())
        mean = tuple(np.mean([v[i] for v in per_l.values()]) for i in (0, 1))
        rate = {n: per_l.get(n, mean) for n in checks}
        rows_i.append({"rule": names[ui], "readout": READOUTS[ri], "read": READS[ki], "t_rel": t_grid[ti],
                       "checks_per_image": total, "false_alarms_per_image": float(sum(checks[n] * rate[n][0] for n in checks)),
                       "windows_100_per_image": total / e.windows[0],
                       "false_decisions_100_per_image": float(sum(checks[n] * rate[n][1] for n in checks) / e.windows[0])})
    # primary claims: direct readout, one read state per age
    prim = []

    def add(pid, what, a, b=None):
        est, bt, jk = a if b is None else (a[0] - b[0], a[1] - b[1], a[2] - b[2])
        lo, hi = bca_interval(bt, est, [jk], e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": bca_p(bt, est, [jk])})

    w0 = e.windows[0]
    P_ = lambda f, r: boots[("pw", FAULTS.index(f), names.index(r), 0, 0, tp, w0)]  # noqa: E731
    F_ = lambda r, ti: boots[("fpr", names.index(r), 0, 0, ti)]  # noqa: E731
    zero = lambda a: (a[0] - e.fpr0, a[1] - e.fpr0, a[2] - e.fpr0)  # noqa: E731
    at = f"at t/t0 = {t_grid[tp]:g}"
    main_, L_ = MAIN_RULE, "data_line_open"
    for pid, f in (("P1", L_), ("P2", "adc_6_1"), ("P3", "adc_5_1")):
        add(pid, f"window power (n = {w0}), {f}, {main_} - band, {at}", P_(f, main_), P_(f, "band"))
    add("P4", f"window power (n = {w0}), {L_}, cusum_pm - cusum_r, {at}", P_(L_, "cusum_pm"), P_(L_, "cusum_r"))
    add("P5", f"window power (n = {w0}), {L_}, {main_} - bandw_pm_half, {at}", P_(L_, main_), P_(L_, "bandw_pm_half"))
    add("P6", f"false-alarm rate of {main_} - {e.fpr0:g}, {at}", zero(F_(main_, tp)))
    add("P7", f"false-alarm rate of {main_} - {e.fpr0:g}, at t/t0 = {t_grid[-1]:g}", zero(F_(main_, nT - 1)))
    add("P8", f"false-alarm rate of comb_pm_dec - {main_}, {at}", F_("comb_pm_dec", tp), F_(main_, tp))
    for p_, a_ in zip(prim, net14.holm(np.array([p_["p"] for p_ in prim]))):
        p_["p_holm"] = float(a_)
    for fn, rows in (("blocks.csv", rows_b), ("fpr.csv", rows_f), ("windows.csv", rows_w), ("detection.csv", rows_d),
                     ("probe_check.csv", rows_p), ("accuracy.csv", rows_a), ("sites.csv", rows_s),
                     ("coverage.csv", rows_c), ("per_image.csv", rows_i), ("primary.csv", prim)):
        net14.write_csv(run_dir / fn, rows)
    S0 = np.load(run_dir / "records" / "tile_0_0.npz")["none"][:len(ref)]
    return {"fpr": rows_f, "detection": rows_d, "accuracy": rows_a, "coverage": rows_c, "primary": prim,
            "site_reference_equal": bool(np.array_equal(S0, ref)), "resume_equal": all(bool(s["resume_equal"]) for s in S)}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E14.1")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()

    e, e14, e9, e11 = E141Config(), E14Config(), E9Config(), E11Config()
    t_grid = list(t_grid_of(MODELS[e14.model], e9))
    if args.smoke:
        t_grid = [1.0, 1e2, 1e4]
        e = dataclasses.replace(e, seed_base=20261239, draws=2, draws_design=4, eval_runs=(2, 1000), acc_seeds=(0,),
                                n_acc_img=100, n_site_img=100, n_range_img=100, n_boot=200)
        e14 = dataclasses.replace(e14, blocks_per_layer=1)
    inputs = [ROOT / "experiments" / n for n in (
        "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py", "E14.1/E14_1_protocol.md",
        "E14.1/independent/e141_check.py", "E14/E14_workload.py", "E14/E14_config.py",
        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E10/E10_detection_bound.py", "E10/E10_config.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py",
        "E3/E3_config.py", "E1/E1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = net14.file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    bad = [n for n, s in INPUT_SHA256.items()
           if not (DATA / n).exists() or hashlib.sha256((DATA / n).read_bytes()).hexdigest() != s]
    if (missing and not args.smoke) or bad:
        print("E14.1: inputs missing or changed: " + ", ".join(missing + bad), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_1": dataclasses.asdict(e), "e14": dataclasses.asdict(e14), "t_grid": t_grid,
                                  "rules": RULES, "faults": FAULTS, "stats": STATS, "readouts": READOUTS,
                                  "reads": READS, "tile_variants": TILE_VARIANTS, "tile_late": TILE_LATE,
                                  "site_faults": SITE_FAULTS, "smoke": args.smoke}))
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
        log.info("%s run %s starting (smoke=%s, %d rules, %d faults, %d time points, %d draws per block)", EXP,
                 runstamp, args.smoke, len(RULES), len(FAULTS), len(t_grid), e.draws)
        snap = io_utils.config_snapshot(e, vars(args), {"runstamp": runstamp, "plan": plan,
                                                        "pcm_drift_version": pcm_drift.__version__,
                                                        "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "records").mkdir(exist_ok=True)
    pj = run_dir / "partial" / "prep.json"
    if not pj.exists():
        arrs, meta = prepare(e, e14, e9, e11, t_grid, args.smoke)
        np.savez(run_dir / "partial" / "prep.npz", **arrs)
        pj.write_text(json.dumps(meta), encoding="utf-8")
        log.info("inputs of the jobs ready: %d blocks (%.0f s)", len(meta["blocks"]), time.perf_counter() - t0)
    nb = len(json.loads(pj.read_text(encoding="utf-8"))["blocks"])
    jobs = [("tile", s, ti) for ti in range(len(e.acc_t)) for s in e.acc_seeds] + \
        [("site", b) for b in range(max(1, e.n_site_img // e14.batch))] + [("block", b) for b in range(nb)]
    with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
        for tag, st, sec in pool.imap_unordered(worker, [(j, e, e14, t_grid, str(run_dir)) for j in jobs]):
            log.info("job %s %s (%.0f s; %.0f s since the start)", tag, st, sec, time.perf_counter() - t0)
    out = tables(run_dir, e, e14, t_grid, jobs)
    # R2: the first block again from scratch
    prep = np.load(run_dir / "partial" / "prep.npz")
    again, old = block_job(0, prep, e, e14, e9, t_grid), np.load(run_dir / "records" / "block_0.npz")
    log.info("R2: block 0 computed again, every record equal: %s",
             all(np.array_equal(np.asarray(v), old[k_], equal_nan=np.asarray(v).dtype.kind == "f") for k_, v in again.items()))
    log.info("site runs: fault-free predictions equal the tile runs: %s; resumed pass equals a full pass: %s",
             out["site_reference_equal"], out["resume_equal"])
    for r in out["fpr"]:
        if r["readout"] == "direct" and r["read"] == "per_time" and r["rule"] in ("const_t0", "band", "comb_pm", MAIN_RULE):
            log.info("fpr %s t/t0 %g: %.4f (%.4f to %.4f), blocks above budget %d", r["rule"], r["t_rel"], r["fpr"],
                     r["fpr_lo"], r["fpr_hi"], r["blocks_above_budget"])
    for r in out["accuracy"]:
        log.info("accuracy %s t/t0 %g: %.4f, loss %.4f (%.4f to %.4f)", r["variant"], r["t_rel"], r["accuracy"],
                 r["loss"], r["loss_lo"], r["loss_hi"])
    for p_ in out["primary"]:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p_["id"], p_["claim"], p_["estimate"], p_["lo"],
                 p_["hi"], p_["p"], p_["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, runstamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
