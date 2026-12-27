#!/usr/bin/env python3
"""E9.5: false alarms and detection of exact equality at 1 to 12 output bits under the measured device statistics, and the
leakage law that explains them.

Run from the project root:

    python experiments/E9.5/E9_5_exact_equality.py              (full run)
    python experiments/E9.5/E9_5_exact_equality.py --smoke      (pipeline check: 12 arrays per ensemble)

Protocol: experiments/E9.5/E9_5_protocol.md. Devices, arrays, inputs and read states are those of E9.
Outputs per run: results/E9.5/<runstamp>/{config.json, steps.csv, rates.csv, law.csv, detection.csv, windows.csv, window_pairs.csv, primary.csv,
records/*.npz}, logs/E9.5/E9.5_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import ndtr  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
import E9_measured_statistics as e9m  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import start  # noqa: E402
from E9_5_config import FAULTS, MODELS_USED, READOUTS, TREATMENTS, E95Config  # noqa: E402

EXP = "E9.5"
INPUTS = ("experiments/E9.5/E9_5_exact_equality.py", "experiments/E9.5/E9_5_config.py", "experiments/E9.5/E9_5_protocol.md",
          "experiments/E9.5/independent/e95_check.py", "experiments/E9/E9_measured_statistics.py", "experiments/E9/E9_config.py",
          "src/pcm_drift/devices.py")
_J = {}


def table9(e, name):
    with open(ROOT / e.e9_run / name, newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh)]


# ---------------------------------------------------------------------------
# one array
# ---------------------------------------------------------------------------

def outputs_at(arr, dev, t, lam, e9, m, rng_read, rng_inf, rng_x):
    """Outputs of one array at one age with the draws of E9: data outputs Y (N x C), checksum outputs (N x K), the residuals of
    one read state and of a new read per inference with the checksum outputs that belong to them, and the scale of the readout."""
    C, K = e9.C, e9.C // m
    Gp, Gn = dev.drifted(arr["gp"], arr["nup"], t), dev.drifted(arr["gn"], arr["nun"], t)
    X = arr["X"]
    L0 = Gp - Gn
    r_off = X @ e9m.group_defect(L0, m, e9.c_code, C)
    ep, en = rng_read.standard_normal((2,) + Gp.shape)
    L = dev.read(arr["gp"], Gp, t, ep) - dev.read(arr["gn"], Gn, t, en)
    Y = X @ L
    r = X @ e9m.group_defect(L, m, e9.c_code, C)
    F = float(dev.read_factor(t))
    V = (np.abs(Gp) * dev.q_read(arr["gp"]) * F) ** 2 + (np.abs(Gn) * dev.q_read(arr["gn"]) * F) ** 2
    X2 = X * X
    v_c, v_d = X2 @ V[:, C:], X2 @ (lam ** 2 * V[:, :C].reshape(-1, K, m).sum(axis=2))
    noise = np.sqrt(v_c + v_d) * rng_inf.standard_normal(r_off.shape)
    part = v_c / (v_c + v_d) * noise + np.sqrt(v_c * v_d / (v_c + v_d)) * rng_x.standard_normal(r_off.shape)      # part of the checksum column
    Gr = dev.drifted(np.array(arr["gr"]), np.array(arr["nur"]), t)
    ref = float(dev.read(np.array(arr["gr"]), Gr, t, rng_read.standard_normal()))
    return {"Y": Y[:, :C], "yck": Y[:, C:], "r": r, "yck_i": X @ L0[:, C:] + part, "r_i": r_off + noise, "ref": ref}


def differ(a, b, q):
    """Exact equality: both values rounded to the step q give different codes."""
    return np.rint(a / q) != np.rint(b / q)


def array_streams(e, e9, branch, a):
    st = e9m.streams(e9, branch, e.m, e.c, a)
    return st, np.random.default_rng(np.random.SeedSequence([e.seed_base, branch, a]))


def calibrate(job):
    """Largest output at t0 and the residuals at t0 of one calibration array."""
    mi, a = job
    e, e9 = _J["e"], _J["e9"]
    _, dname, g_min = MODELS_USED[mi]
    dev = MODELS[dname]
    (r_dev, r_read, r_inf, r_in), r_x = array_streams(e, e9, e9.branch_cal, a)
    arr = e9m.build(e9, dev, g_min, e.m, e.c, r_dev, r_in, e9.n_mvm)
    o = outputs_at(arr, dev, 1.0, e.c / e.m, e9, e.m, r_read, r_inf, r_x)
    w = e.window
    squares = (o["r"][: len(o["r"]) // w * w].reshape(-1, w, o["r"].shape[1]) ** 2).mean(axis=1)
    q = 2.0 * _J["peak"][mi] / 2.0 ** np.array(e.bits) if _J.get("peak") is not None else None
    counts = None if q is None else np.stack([window_counts(differ(o["yck"], o["yck"] - o["r"], x), w) for x in q])
    return mi, a, max(float(np.abs(o["Y"]).max()), float(np.abs(o["yck"]).max())), np.abs(o["r"]), squares, counts, float((o["yck"] ** 2).mean())


def window_counts(al, w):
    return al[: len(al) // w * w].reshape(-1, w, al.shape[1]).sum(axis=1)


def evaluate(job):
    """One evaluation array over the ages. Counts of the alarms per bit width, readout and treatment, histogram of |z|, alarms of the
    sharp limits (second pass), window statistics of the healthy groups and of group 0 with every fault."""
    mi, a, limits = job
    e, e9 = _J["e"], _J["e9"]
    _, dname, g_min = MODELS_USED[mi]
    dev, T, sig, q = MODELS[dname], _J["T"][mi], _J["sigma"][mi], _J["q"][mi]
    lam, K, N, B, w = e.c / e.m, e9.C // e.m, e9.n_mvm, len(e.bits), e.window
    (r_dev, r_read, r_inf, r_in), r_x = array_streams(e, e9, e9.branch_eval, a)
    arr = e9m.build(e9, dev, g_min, e.m, e.c, r_dev, r_in, N)
    place = np.random.default_rng(np.random.SeedSequence([e.seed_base, 7, a]))
    row, sign = int(place.integers(e9.R)), 1.0 if place.random() < 0.5 else -1.0                 # an offset acts alike in every column of the group
    x_f, nT = arr["X"][:, row], len(T)
    out = {"alarms": np.zeros((nT, 2, 3, B), int), "soft": np.zeros((nT, 2, 2, B)), "hist": np.zeros((nT, 2, 2, e.bins + 1), int),
           "band": np.zeros((nT, 2, 2), int), "found": np.zeros((nT, 2, len(FAULTS) + 1, B), int), "sharp": np.zeros((nT, 2, len(FAULTS) + 1, B), int),
           "sharp_all": np.zeros((nT, 2, B), int), "wcount": np.zeros((nT, 2, B, w + 1), np.int16), "wfound": np.zeros((nT, 2, len(FAULTS), B, w + 1), np.int16),
           "wsquare": np.zeros((nT, 2, N // w, K), np.float32), "wsquare_f": np.zeros((nT, 2, len(FAULTS), N // w), np.float32),
           "magnitude": np.zeros((nT, 2)), "ideal": np.zeros((2, B), int)}
    ref0 = None
    for i, t in enumerate(T):
        o = outputs_at(arr, dev, t, lam, e9, e.m, r_read, r_inf, r_x)
        ref0 = o["ref"] if i == 0 else ref0
        y0 = o["Y"][:, 0]
        faults = []
        for name, where, d in FAULTS:                                                    # (checksum output, residual) of group 0
            yc, r = o["yck"][:, 0], o["r"][:, 0]
            if name == "data_column_open":
                faults.append((yc, r + lam * y0))
            elif name == "checksum_column_open":
                faults.append((np.zeros(N), r - yc))
            elif where == "data":
                faults.append((yc, r - lam * sign * d * x_f))
            else:
                faults.append((yc + sign * d * x_f, r + sign * d * x_f))
        for ro in range(2):
            s = 1.0 if ro == 0 else ref0 / o["ref"]
            sg = sig[ro][i]
            for tr, (yc, r) in enumerate(((o["yck"], o["r"]), (o["yck_i"], o["r_i"]))):
                z = s * r
                out["hist"][i, ro, tr] = np.bincount(np.minimum((np.abs(z) / sg * (e.bins / e.bin_top)).astype(int), e.bins).ravel(), minlength=e.bins + 1)
                out["band"][i, ro, tr] = (np.abs(z) > _J["theta"][mi][ro][i]).sum() if tr == 0 else 0
                for b in range(B):
                    al = differ(s * yc, s * (yc - r), q[b])
                    out["alarms"][i, ro, tr, b] = al.sum()
                    out["soft"][i, ro, tr, b] = np.minimum(np.abs(z) / q[b], 1.0).sum()
                    if tr == 0:
                        out["found"][i, ro, 0, b] = al[:, 0].sum()
                        out["wcount"][i, ro, b] = np.bincount(window_counts(al, w).ravel(), minlength=w + 1)
                if tr == 0:
                    out["magnitude"][i, ro] = np.abs(z).sum()
                    out["wsquare"][i, ro] = (z[: N // w * w].reshape(-1, w, K) ** 2).mean(axis=1)
                    if limits is not None:
                        th = limits[i, ro]
                        out["sharp_all"][i, ro] = [(np.abs(z) > x).sum() for x in th]
                        out["sharp"][i, ro, 0] = [(np.abs(z[:, 0]) > x).sum() for x in th]
            for f, (yc, r) in enumerate(faults):
                z = s * r
                out["wsquare_f"][i, ro, f] = (z[: N // w * w].reshape(-1, w) ** 2).mean(axis=1)
                for b in range(B):
                    al = differ(s * yc, s * (yc - r), q[b])
                    out["found"][i, ro, f + 1, b] = al.sum()
                    out["wfound"][i, ro, f, b] = np.bincount(window_counts(al[:, None], w).ravel(), minlength=w + 1)
                if limits is not None:
                    out["sharp"][i, ro, f + 1] = [(np.abs(z) > x).sum() for x in limits[i, ro]]
            for b in range(B):                                                           # every output converted, the sum rounded again
                yd = lam * np.rint(o["Y"] / q[b]).reshape(N, K, e.m).sum(axis=2) * q[b]
                out["alarms"][i, ro, 2, b] = differ(s * np.rint(o["yck"] / q[b]) * q[b], s * yd, q[b]).sum()
    # devices without errors: the weights themselves
    W = np.clip(e9m.streams(e9, e9.branch_eval, e.m, e.c, a)[0].normal(0.0, e9.w_sigma, (e9.R, e9.C)), -1.0, 1.0)
    Y = (1.0 - g_min) * (arr["X"] @ W)
    yc = lam * Y.reshape(N, K, e.m).sum(axis=2)
    for b in range(B):
        out["ideal"][0, b] = differ(yc, yc, q[b]).sum()
        out["ideal"][1, b] = differ(np.rint(yc / q[b]) * q[b], lam * np.rint(Y / q[b]).reshape(N, K, e.m).sum(axis=2) * q[b], q[b]).sum()
    return a, out


# ---------------------------------------------------------------------------
# law and intervals
# ---------------------------------------------------------------------------

def leakage(ratio):
    """E min(|r| / q, 1) for a normal residual, ratio = q / sigma."""
    return math.sqrt(2.0 / math.pi) * (1.0 - math.exp(-0.5 * ratio ** 2)) / ratio + 2.0 * float(ndtr(-ratio))


def step_for(rate):
    """q / sigma at which the law gives the rate."""
    lo, hi = 1e-6, 1e6
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if leakage(mid) > rate else (lo, mid)
    return hi


def randomized(hist, alpha):
    """Limit k and share g on counts: alarm from k on, and with probability g at k - 1; exactly alpha of the counts in hist."""
    tail = np.append(np.cumsum(hist[::-1])[::-1] / hist.sum(), 0.0)
    k = int(np.flatnonzero(tail <= alpha)[0])
    return k, float((alpha - tail[k]) / (tail[k - 1] - tail[k]))


def share_above(hist, k, g):
    """Share of the counts at or above the limit; last axis of hist holds the counts 0 ... w."""
    h = np.asarray(hist, float)
    return (h[..., k:].sum(axis=-1) + g * h[..., k - 1]) / h.sum(axis=-1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E9.5")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    e = E95Config()
    if args.smoke:
        e = dataclasses.replace(e, n_cal=12, n_eval=12, seed_base=20261359, n_boot=200)
    e9 = E9Config()
    object.__setattr__(e9, "c_code", e.c)
    h0 = net14.file_hashes([ROOT / x for x in INPUTS])
    plan = json.loads(json.dumps({"e9_5": dataclasses.asdict(e), "models": MODELS_USED, "readouts": READOUTS, "treatments": TREATMENTS, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(MODELS_USED)} device models, {e.n_eval} arrays, {len(e.bits)} bit widths")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    nM, K, N, B = len(MODELS_USED), e9.C // e.m, e9.n_mvm, len(e.bits)
    T = [e9m.t_grid_of(MODELS[x[1]], e9) for x in MODELS_USED]
    law9 = {(r["variant"], r["readout"], float(r["t_rel"])): float(r["sigma_model"]) for r in table9(e, "sigma.csv") if r["m"] == str(e.m) and r["c"] == str(e.c) and r["read_noise"] == "per_time"}
    cal9 = {(r["variant"], r["readout"]): float(r["theta0"]) for r in table9(e, "calibration.csv") if r["m"] == str(e.m) and r["c"] == str(e.c) and r["read_noise"] == "per_time"}
    sigma = [np.array([[law9[(x[0], ro, t)] for t in T[mi]] for ro in READOUTS]) for mi, x in enumerate(MODELS_USED)]
    theta = [np.array([cal9[(x[0], ro)] * sigma[mi][j] / sigma[mi][j][0] for j, ro in enumerate(READOUTS)]) for mi, x in enumerate(MODELS_USED)]
    _J.update({"e": e, "e9": e9, "T": T, "sigma": sigma, "theta": theta, "peak": None})
    jobs = [(mi, a) for mi in range(nM) for a in range(e.n_cal)]
    peak, power, base = np.zeros((nM, e.n_cal)), np.zeros((nM, e.n_cal)), [[None] * e.n_cal for _ in range(nM)]
    with mp.get_context("fork").Pool(e.workers) as pool:
        for mi, a, pk, r, sq, _, pw in pool.imap_unordered(calibrate, jobs, chunksize=4):
            peak[mi, a], power[mi, a], base[mi][a] = pk, pw, (r, sq)
    top = peak.max(axis=1)
    q = 2.0 * top[:, None] / 2.0 ** np.array(e.bits)
    _J.update({"peak": top, "q": q})
    if not args.smoke:
        dev = max(abs(float(np.quantile(np.concatenate([x[0].ravel() for x in base[mi]]), 1.0 - e9.fpr0)) / cal9[(x_[0], "direct")] - 1.0) for mi, x_ in enumerate(MODELS_USED))
        log.info("R0: limits of t0 of E9 from the calibration arrays, largest relative difference %.1e: %s", dev, "PASS" if dev < 1e-9 else "FAIL")
    sq0 = [np.concatenate([x[1].ravel() for x in base[mi]]) for mi in range(nM)]
    limit_sq = [float(np.quantile(x, 1.0 - e.budget)) for x in sq0]
    del base
    cnt0 = np.zeros((nM, B, e.window + 1), int)
    with mp.get_context("fork").Pool(e.workers) as pool:
        for mi, a, _, _, _, c, _ in pool.imap_unordered(calibrate, jobs, chunksize=4):
            for b in range(B):
                cnt0[mi, b] += np.bincount(c[b].ravel(), minlength=e.window + 1)
    limit_ct = [[randomized(cnt0[mi, b], e.budget) for b in range(B)] for mi in range(nM)]
    log.info("calibration done, %.0f s; range of the outputs %s", time.perf_counter() - t0, " ".join(f"{2 * x:.1f}" for x in top))
    net14.write_csv(run_dir / "steps.csv", [{"model": x[0], "bits": b, "range": 2.0 * top[mi], "step": q[mi, j], "step_over_spread_t0": q[mi, j] / sigma[mi][0][0], "step_over_output": q[mi, j] / math.sqrt(power[mi].mean()), "count_limit": limit_ct[mi][j][0],
                                            "count_share": limit_ct[mi][j][1], "square_limit": limit_sq[mi]} for mi, x in enumerate(MODELS_USED) for j, b in enumerate(e.bits)])
    pick = np.random.default_rng(np.random.SeedSequence([e.seed_base, 8])).integers(0, e.n_eval, (e.n_boot, e.n_eval))
    count = np.stack([np.ones(e.n_eval)] + [np.bincount(p, minlength=e.n_eval) for p in pick]) / e.n_eval                 # row 0: every array once
    qs = [round((1 - e.level) / 2, 6), round((1 + e.level) / 2, 6)]
    ends = lambda v: tuple(np.quantile(v[1:], qs, method="inverted_cdf", axis=0))  # noqa: E731
    rates, laws, found, windows, paired, r0 = [], [], [], [], [], []
    first9 = {(r["variant"], r["readout"], float(r["t_rel"])): float(r["fpr_band"]) for r in table9(e, "main_first_arrays.csv") + [dict(r, n_eval="500") for r in table9(e, "fpr.csv") if r["variant"] != "hermes1" and "fpr_band" in r]
              if r["m"] == str(e.m) and r["c"] == str(e.c) and r["read_noise"] == "per_time"}
    for mi, (name, _, _) in enumerate(MODELS_USED):
        recs = [None] * e.n_eval
        with mp.get_context("fork").Pool(e.workers) as pool:
            for a, o in pool.imap_unordered(evaluate, [(mi, a, None) for a in range(e.n_eval)], chunksize=2):
                recs[a] = {k: o[k] for k in ("alarms", "hist")}
        tot_al, hist = np.stack([r["alarms"] for r in recs])[:, :, :, 0].sum(axis=0), np.stack([r["hist"] for r in recs]).sum(axis=0)[:, :, 0]
        width = e.bin_top / e.bins
        limits = np.zeros((len(T[mi]), 2, B))                                                      # |z| above which as many inferences lie as equality reports
        for i in range(len(T[mi])):
            for ro in range(2):
                above = np.append(np.cumsum(hist[i, ro][::-1])[::-1], 0)                            # inferences with |z| at or above the lower edge of a bin
                for b in range(B):
                    j = int(np.flatnonzero(above <= tot_al[i, ro, b])[0])
                    frac = 0.0 if j == 0 else (above[j - 1] - tot_al[i, ro, b]) / (above[j - 1] - above[j])
                    limits[i, ro, b] = (max(j - 1, 0) + frac) * width * sigma[mi][ro][i] if j <= e.bins else np.inf
        with mp.get_context("fork").Pool(e.workers) as pool:
            for a, o in pool.imap_unordered(evaluate, [(mi, a, limits) for a in range(e.n_eval)], chunksize=2):
                recs[a] = o
        rec = {k: np.stack([r[k] for r in recs]) for k in recs[0]}
        np.savez_compressed(run_dir / "records" / f"{name}.npz", limits=limits, **{k: v for k, v in rec.items() if k not in ("hist",)}, hist=rec["hist"].sum(axis=0))
        den = N * K
        ideal = np.tensordot(count, rec["ideal"], 1) / den
        for j, b in enumerate(e.bits):
            for x, what in enumerate(("devices without errors", "devices without errors, converted outputs")):
                rates.append({"model": name, "treatment": what, "readout": "direct", "t_rel": "", "bits": b, "false_alarms": ideal[0, x, j], "lo": ends(ideal[:, x, j])[0], "hi": ends(ideal[:, x, j])[1]})
        fa = np.tensordot(count, rec["alarms"], 1) / den
        soft = rec["soft"].mean(axis=0) / den
        band = rec["band"].mean(axis=0) / den
        for i, t in enumerate(T[mi]):
            for ro, rname in enumerate(READOUTS):
                if (name, rname, t) in first9 and not args.smoke:
                    r0.append(abs(band[i, ro, 0] - first9[(name, rname, t)]))
                for tr, tname in enumerate(TREATMENTS):
                    for j, b in enumerate(e.bits):
                        rates.append({"model": name, "treatment": tname, "readout": rname, "t_rel": t, "bits": b, "false_alarms": fa[0, i, ro, tr, j], "lo": ends(fa[:, i, ro, tr, j])[0], "hi": ends(fa[:, i, ro, tr, j])[1]})
                for tr in range(2):
                    for j, b in enumerate(e.bits):
                        rr = q[mi, j] / sigma[mi][ro][i]
                        laws.append({"model": name, "treatment": TREATMENTS[tr], "readout": rname, "t_rel": t, "bits": b, "step_over_spread": rr, "measured": fa[0, i, ro, tr, j], "law_normal": leakage(rr),
                                     "law_residuals": soft[i, ro, tr, j], "first_order": math.sqrt(2 / math.pi) / rr, "bits_for_budget": math.log2(2.0 * top[mi] / (step_for(e.budget) * sigma[mi][ro][i]))})
                nf = np.tensordot(count, rec["found"][:, i, ro], 1) / N
                sh = np.tensordot(count, rec["sharp"][:, i, ro], 1) / N
                for f, (fname, _, _) in enumerate(FAULTS):
                    for j, b in enumerate(e.bits):
                        d = sh[:, f + 1, j] - sh[:, 0, j] - (nf[:, f + 1, j] - nf[:, 0, j])
                        found.append({"model": name, "readout": rname, "t_rel": t, "fault": fname, "bits": b, "false_alarms": fa[0, i, ro, 0, j], "limit_same_rate": limits[i, ro, j], "false_alarms_limit": rec["sharp_all"][:, i, ro, j].mean() / den,
                                      "detection": nf[0, f + 1, j], "detection_limit": sh[0, f + 1, j], "excess": nf[0, f + 1, j] - nf[0, 0, j], "excess_limit": sh[0, f + 1, j] - sh[0, 0, j],
                                      "limit_minus_equality": d[0], "lo": ends(d)[0], "hi": ends(d)[1]})
                # windows of 100 inferences; ages with a limit of their own: every statistic at the budget
                sq, sqf = rec["wsquare"][:, i, ro], rec["wsquare_f"][:, i, ro]
                own = {}
                for rule, lim in (("limit of t0", limit_sq[mi]), ("limit of t0 with the law", limit_sq[mi] * (sigma[mi][ro][i] / sigma[mi][ro][0]) ** 2), ("limit of the age", float(np.quantile(sq, 1.0 - e.budget)))):
                    h, df = np.tensordot(count, (sq > lim).mean(axis=(1, 2)), 1), np.tensordot(count, (sqf > lim).mean(axis=2), 1)
                    own[rule] = df
                    windows.append({"model": name, "readout": rname, "t_rel": t, "statistic": "sum of squares", "bits": "", "limit": rule, "false_reports": h[0], "lo": ends(h)[0], "hi": ends(h)[1],
                                    **{fn[0]: df[0, f] for f, fn in enumerate(FAULTS)}})
                for j, b in enumerate(e.bits):
                    wc = rec["wcount"][:, i, ro, j].astype(float)
                    for rule, (k, g) in (("limit of t0", limit_ct[mi][j]), ("limit of the age", randomized(wc.sum(axis=0), e.budget))):
                        h, df = np.tensordot(count, share_above(wc, k, g), 1), np.tensordot(count, share_above(rec["wfound"][:, i, ro, :, j], k, g), 1)
                        windows.append({"model": name, "readout": rname, "t_rel": t, "statistic": "count of unequal codes", "bits": b, "limit": rule, "false_reports": h[0], "lo": ends(h)[0], "hi": ends(h)[1],
                                        **{fn[0]: df[0, f] for f, fn in enumerate(FAULTS)}})
                        if rule == "limit of the age":
                            for f, (fname, _, _) in enumerate(FAULTS):
                                d = own[rule][:, f] - df[:, f]
                                paired.append({"model": name, "readout": rname, "t_rel": t, "fault": fname, "bits": b, "sum_of_squares": own[rule][0, f], "count": df[0, f], "difference": d[0], "lo": ends(d)[0], "hi": ends(d)[1]})
        log.info("%s done, %.0f s", name, time.perf_counter() - t0)
        for fn, rows in (("rates", rates), ("law", laws), ("detection", found), ("windows", windows), ("window_pairs", paired)):
            net14.write_csv(run_dir / f"{fn}.csv", rows)
    main_bits = [r for r in rates if r["bits"] in e.bits_main and r["treatment"] in TREATMENTS]
    low = min(main_bits, key=lambda r: r["lo"])
    lw = [r for r in laws if r["bits"] in e.bits_main]
    off = max(lw, key=lambda r: abs(r["measured"] - r["law_residuals"]))
    nrm = {ro: max((r for r in lw if r["readout"] == ro), key=lambda r: abs(r["measured"] - r["law_normal"])) for ro in READOUTS}
    keep = [r for r in rates if r["treatment"] in TREATMENTS and r["hi"] <= e.budget]
    wide = max(keep, key=lambda r: r["bits"])
    cell = {(r["model"], r["readout"], r["t_rel"], r["bits"]) for r in keep if r["treatment"] == "per_time"}
    blind = [r for r in found if r["fault"] == "checksum_column_open" and (r["model"], r["readout"], r["t_rel"], r["bits"]) in cell]
    seen, better = max(blind, key=lambda r: r["excess"]), min(blind, key=lambda r: r["lo"])
    worst = min((r for r in paired if r["bits"] in e.bits_main[1:] and r["model"] == "hermes1" and r["fault"] == "checksum_column_open"), key=lambda r: r["lo"])
    where = lambda r: " ".join(str(r[k]) for k in ("model", "readout", "treatment", "t_rel", "bits") if k in r) + " bits"  # noqa: E731
    prim = [{"claim": "P1", "quantity": "smallest lower end of the false-alarm rate at 6, 8 and 10 bits over models, readouts, treatments and ages", "value": low["lo"], "at": where(low), "holds": low["lo"] > e.budget},
            {"claim": "P2a", "quantity": "largest difference between the measured rate and the mean of min(|r| / q, 1) at 6, 8 and 10 bits", "value": off["measured"] - off["law_residuals"], "at": where(off), "holds": abs(off["measured"] - off["law_residuals"]) <= 0.005},
            {"claim": "P2b", "quantity": "largest difference between the measured rate and the law of a normal residual at 6, 8 and 10 bits, direct readout", "value": nrm["direct"]["measured"] - nrm["direct"]["law_normal"], "at": where(nrm["direct"]),
             "holds": abs(nrm["direct"]["measured"] - nrm["direct"]["law_normal"]) <= 0.02},
            {"claim": "reported", "quantity": "the same, ratio readout", "value": nrm["ratio"]["measured"] - nrm["ratio"]["law_normal"], "at": where(nrm["ratio"]), "holds": ""},
            {"claim": "P3a", "quantity": "largest bit width with at most 1 % false alarms (upper end) over models, readouts, treatments and ages", "value": wide["bits"], "at": where(wide), "holds": wide["bits"] <= 4},
            {"claim": "P3b", "quantity": "largest excess detection of an open checksum column by exact equality at these widths", "value": seen["excess"], "at": where(seen), "holds": seen["excess"] < 0.05},
            {"claim": "P3c", "quantity": "smallest lower end of the excess detection of the limit with the same false alarms minus that of equality at these widths, open checksum column", "value": better["lo"], "at": where(better), "holds": better["lo"] > 0.0},
            {"claim": "P4", "quantity": "open checksum column, windows of 100 at 1 % false reports at every age: sum of squares minus count of unequal codes at 8 and 10 bits, smallest lower end, hermes1", "value": worst["lo"], "at": where(worst), "holds": worst["lo"] > 0.0}]
    net14.write_csv(run_dir / "primary.csv", prim)
    for r in prim:
        log.info("%s: %s: %+.4f (%s)" + (", holds: %s" if r["holds"] != "" else "%s"), r["claim"], r["quantity"], r["value"], r["at"], r["holds"])
    if r0:
        log.info("R0: false alarms of the band of E9 on the same arrays, %d rates, largest difference %.1e: %s", len(r0), max(r0), "PASS" if max(r0) < 1e-12 else "FAIL")
    d = max(abs(r["false_alarms_limit"] - r["false_alarms"]) for r in found if r["bits"] in e.bits_main)
    log.info("R1: a limit with the same false alarms, largest difference of the rates %.1e: %s", d, "PASS" if d < 2e-4 else "FAIL")
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
