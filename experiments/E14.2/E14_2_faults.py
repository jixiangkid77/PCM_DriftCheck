#!/usr/bin/env python3
"""E14.2: which faults of columns, converters, checksum columns and rows the rule of E15.1 finds on the
trained network while in use, which ones the comparison of two renewals finds, what is left of them
after a renewal that took place with the fault, and what the classes cost in accuracy.

Run from the project root:

    python experiments/E14.2/E14_2_faults.py              (full run)
    python experiments/E14.2/E14_2_faults.py --smoke      (pipeline check, on development arrays)
    python experiments/E14.2/E14_2_faults.py --resume results/E14.2/<runstamp>

Outputs per run: results/E14.2/<runstamp>/{config.json, renewal_limits.csv, healthy.csv, faults.csv,
accuracy.csv, primary.csv, records/{dev_<b>, block_<b>, net_<seed>}.npz}, logs/E14.2/E14.2_<runstamp>.log.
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
from E3_1_backtest_scale import LIB_MODULES  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E14_config import E14Config, INPUT_SHA256  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_1_config import E141Config  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E15_config import FAULTS as FAULTS15, E15Config  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import OFFSETS as OFFSETS4, RULES as RULES151, SPREADS, E151Config  # noqa: E402
import E15_1_group_spread as e151  # noqa: E402
from E14_2_config import FAULTS, LIMITS, MAIN, NET_FAULTS, RENEWAL, RULES, E142Config  # noqa: E402

EXP = "E14.2"
DATA = ROOT / "data" / "E14"
PLAN = [next(r for r in RULES151 if r[0] == n) for n in RULES]                # (name, offset, spread)


# ---------------------------------------------------------------------------
# an array with a fault
# ---------------------------------------------------------------------------

def sites(bi, d, R, K, m, e151c, e142):
    """E15.1's site (group, row, column, eight cells, polarity) and a second column."""
    fp = e15m.fault_plan(1, bi, d, R, K, m, e151c)
    rng = np.random.default_rng(np.random.SeedSequence([e142.seed_base, 3, bi, d]))
    fp["j2"] = int((fp["j1"] + 1 + rng.integers(m - 1)) % m)
    fp["near"] = fp["j1"] + 1 if fp["j1"] < m - 1 else fp["j1"] - 1
    return fp


class Array(e151.Array):
    """E15.1's array; with a fault set, every read, probe and renewal sees it."""
    fault = None
    fp = None

    def far(self, i, a):
        return float(net14.far(self.arr["gt_p"][i, a], self.g_min))

    def outputs(self, X, S):
        """Outputs of every column for the inputs X with the present fault, before conversion."""
        f, fp, m, C = self.fault, self.fp, self.m, self.C
        if f in ("word_line_open", "dac_7_1", "dac_7_0"):
            X = X.copy()
            if f == "word_line_open":
                X[:, fp["i1"]] = 0.0
            else:
                c = np.rint(255.0 * X[:, fp["i1"]]).astype(np.int64)
                X[:, fp["i1"]] = (c | 128 if f == "dac_7_1" else c & 127) / 255.0
        y = X @ (S["Rp"] - S["Rn"])
        if f is None:
            return y
        g = fp["g"]
        col = lambda j: g * m + j if j < m else C + g  # noqa: E731
        if f == "word_line_break":                                            # the row ends before the checksum columns
            i = fp["i1"]
            y[:, C:] -= X[:, [i]] * (S["Rp"] - S["Rn"])[i, C:]
        lines = {"data_line_open": (fp["j1"],), "checksum_line_open": (m,), "two_lines_open": (fp["j1"], fp["j2"]),
                 "line_and_adc_5_1": (fp["j1"],), "data_line_half": (fp["j1"],)}.get(f, ())
        for j in lines:
            G = S["Rp" if fp["pol"] == 0 else "Rn"][:, col(j)] * (1.0 if fp["pol"] == 0 else -1.0)
            r = slice(self.R // 2, None) if f == "data_line_half" else slice(None)     # the half behind the break
            y[:, col(j)] -= X[:, r] @ G[r]
        if f in ("data_pair_open", "checksum_pair_open"):
            y[:, col(fp["j1"] if f[0] == "d" else m)] = 0.0
        if f in ("data_device_stuck", "checksum_device_stuck", "data_group8_stuck"):
            cells = zip(fp["i8"], fp["j8"]) if f == "data_group8_stuck" else [(fp["i1"], fp["j1"] if f[0] == "d" else m)]
            for i, j in cells:
                y[:, col(j)] += X[:, i] * (self.far(i, col(j)) - S["Rp"][i, col(j)])
        if f == "data_short":
            a, b = col(fp["j1"]), col(fp["near"])
            y[:, a] = y[:, b] = 0.5 * (y[:, a] + y[:, b])
        if f.startswith("offset_"):
            y[:, col(fp["j1"])] += int(f.split("_")[1]) * self.q
        if f.startswith("gain_"):
            y[:, col(fp["j1"])] *= 1.0 - int(f.split("_")[1]) / 100.0
        return y

    def convert(self, X, S, white, z):
        y = self.outputs(X, S)
        cd = e141.codes(y[:, :self.C], self.q, self.e.adc_bits_data)
        ck = e141.codes(y[:, self.C:], self.q * self.stp, self.e.adc_bits_ck)
        f, fp = self.fault, self.fp
        if f is not None:
            a = fp["g"] * self.m + fp["j1"]
            if f == "data_dead":
                cd[:, a] = 0
            elif f.startswith("adc_"):
                b, v = map(int, f.split("_")[1:])
                cd[:, a] = e141.stuck_code(cd[:, a], b, v)
            elif f == "line_and_adc_5_1":
                a2 = fp["g"] * self.m + fp["j2"]
                cd[:, a2] = e141.stuck_code(cd[:, a2], 5, 1)
            elif f.startswith("ckadc_"):
                b, v = map(int, f.split("_")[1:])
                u = ck[:, fp["g"]] & 1023
                u = (u | (1 << b)) if v else (u & ~(1 << b))
                ck[:, fp["g"]] = np.where(u > 511, u - 1024, u)
        return cd, ck

    def renewal(self, t, Xl, Xt, states=None):
        """A renewal with the present fault: what the checker keeps, the probe's data codes and the zero
        codes. states: the two read states, so that a fault meets the states of the healthy array."""
        rd = self.read
        if states is not None:
            it = iter(states)
            self.read = lambda age: next(it)
        else:
            kept = []

            def read(age):
                kept.append(rd(age))
                return kept[-1]
            self.read = read
        try:
            k = self.renew(t, Xl, Xt, False)
        finally:
            self.read = rd
        S = states[0] if states is not None else kept[0]
        cd, _ = self.convert(self.p[None], S, False, None)
        c0, k0 = self.convert(np.zeros((1, self.R)), S, False, None)
        k["y"], k["zero"] = cd[0].astype(float), max(int(np.abs(c0).max()), int(np.abs(k0).max()) * self.stp)
        return k, (states if states is not None else kept)


def compare(k1, k0, T):
    """The four comparisons of a renewal k1 with the one before, k0, for one array; T: the target
    weights of the data columns, every row scaled to length 1."""
    oi = OFFSETS4.index("p1")
    s = e151.spreads(k0["ms"])[SPREADS.index("shrunk"), oi]
    y1, y0 = k1["y"], k0["y"]                                                 # codes of the probe's data columns
    dy = y1 - float(y1 @ y0) / max(float(y0 @ y0), 1e-12) * y0
    spread = np.sqrt(np.median(dy ** 2) / 0.455) + 0.3                        # 0.3 steps: the rounding of the codes
    return np.array([np.abs((k1["P"] - k0["P"]) / s).max(), (k1["ms"][oi] / k0["ms"][oi]).max(),
                     np.abs(dy).max() / max(float(np.abs(y0).mean()), 1e-12), np.abs(T @ dy).max() / spread])


def unit_rows(W):
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def windows(A, X, S, k, lim, g=None):
    """Window decisions of every rule for the inputs X in the read state S (rules x windows x K or 1)."""
    c, s, *_ = A.healthy(X, S, False)
    sel = slice(None) if g is None else slice(g, g + 1)
    u = A.statistics(X, c, s, k, slice(None))[e151.OI]
    q = e151.spreads(k["ms"])
    out = []
    for _, o, sp in PLAN:
        oi, si = OFFSETS4.index(o), SPREADS.index(sp)
        a, b = e15m.window_mr((u[oi] / q[si, oi])[:, sel], A.e.window)
        out.append(np.maximum(a / lim[si, oi, 0], np.sqrt(b / lim[si, oi, 1])))
    return np.stack(out).astype(np.float32)


def dev_job(bi, prep, e15, e14, e9, e142):
    """The comparisons of healthy development arrays: draws x ages x comparisons."""
    ages = [t for t in e142.t if t > 1.0]
    out = np.zeros((min(4, len(prep[f"Xl{bi}"])), len(ages), len(RENEWAL)))
    for d in range(len(out)):
        X = prep[f"Xl{bi}"][d] / 255.0
        Xl, Xt = X[:e15.n_learn], X[e15.n_learn:]
        A = Array(prep[f"W{bi}"].astype(np.float64), Xl, MODELS[e14.model], e15, e14, e9, np.random.SeedSequence([e142.seed_base, 2, bi, d]))
        for ti, t in enumerate(ages):
            k0, _ = A.renewal(t / 2.0, Xl, Xt)
            k1, _ = A.renewal(t, Xl, Xt)
            out[d, ti] = compare(k1, k0, unit_rows(prep[f"W{bi}"].astype(np.float64)))
    return {"compare": out}


def block_job(bi, prep, lim, e15, e151c, e14, e9, e142):
    """Every fault in every array of a block: windows in use after a healthy renewal, the comparison of
    the next renewal, and windows after a renewal that took place with the fault."""
    nR, nT, nF, D = len(RULES), len(e142.t), len(FAULTS), e142.draws
    nw = prep[f"Xe{bi}"].shape[1] // e15.window
    K = prep[f"W{bi}"].shape[1] // e14.m
    rec = {"healthy": np.zeros((nR, nT, D, nw, K), np.float32), "faulty": np.zeros((nR, nT, D, nw, nF), np.float32),
           "absorbed": np.zeros((nR, nT, D, nw, nF), np.float32), "compare": np.zeros((nT, D, nF + 1, len(RENEWAL))),
           "zero": np.zeros((nT, D, nF + 1)), "changed": np.zeros((nT, D, nF))}
    T_ = unit_rows(prep[f"W{bi}"].astype(np.float64))
    for d in range(D):
        X = {k_: prep[f"{k_}{bi}"][d] / 255.0 for k_ in ("Xl", "Xe")}
        Xl, Xt, Xe = X["Xl"][:e15.n_learn], X["Xl"][e15.n_learn:], X["Xe"]
        A = Array(prep[f"W{bi}"].astype(np.float64), Xl, MODELS[e14.model], e15, e14, e9, np.random.SeedSequence([e151c.seed_base, 1, bi, d]))
        A.fp = sites(bi, d, A.R, A.K, A.m, e151c, e142)
        g = A.fp["g"]
        for ti, t in enumerate(e142.t):
            k0, _ = A.renewal(max(t / 2.0, 1.0), Xl, Xt)
            S = A.read(t)
            rec["healthy"][:, ti, d] = windows(A, Xe, S, k0, lim)
            c0, s0, *_ = A.healthy(Xe, S, False)
            k1, states = A.renewal(t, Xl, Xt)
            S1 = A.read(t)
            rec["compare"][ti, d, 0], rec["zero"][ti, d, 0] = compare(k1, k0, T_), k1["zero"]
            for fi, f in enumerate(FAULTS):
                A.fault = f
                rec["faulty"][:, ti, d, :, fi] = windows(A, Xe, S, k0, lim, g)[..., 0]
                c, s, *_ = A.healthy(Xe, S, False)
                rec["changed"][ti, d, fi] = float(((c[:, g] != c0[:, g]) | (s[:, g] != s0[:, g])).mean())
                kf, _ = A.renewal(t, Xl, Xt, states)
                rec["compare"][ti, d, fi + 1], rec["zero"][ti, d, fi + 1] = compare(kf, k0, T_), kf["zero"]
                rec["absorbed"][:, ti, d, :, fi] = windows(A, Xe, S1, kf, lim, g)[..., 0]
                A.fault = None
    return rec


# ---------------------------------------------------------------------------
# network with one fault in every tile
# ---------------------------------------------------------------------------

class TiledNet(e141.TiledNet):
    def delta(self, name, col, a, j, fault, pol):
        """Change of the output of column j of row tile a; the classes that E14.1 does not have."""
        ra = a * 128
        X, q, M = col[:, ra:ra + 128], self.q[name][a], self.M[name][ra:ra + 128]
        code = lambda y, s: np.clip(np.rint(y / s), -128, 127)  # noqa: E731
        y = X @ M[:, j]
        old = code(y, q[j])
        if fault == "data_line_half":
            h = X.shape[1] // 2
            lost = self.Mp[name][ra:ra + 128, j] if pol == 0 else -self.Mn[name][ra:ra + 128, j]
            new = code(y - X[:, h:] @ lost[h:], q[j])
        elif fault == "data_dead":
            new = np.zeros_like(old)
        elif fault.startswith("offset_"):
            new = code(y + int(fault.split("_")[1]) * q[j], q[j])
        elif fault.startswith("gain_"):
            new = code(y * (1.0 - int(fault.split("_")[1]) / 100.0), q[j])
        else:
            raise ValueError(fault)
        return ((new - old) * q[j]).astype(np.float32)

    def layer(self, name, inp, faults=()):
        whole = [f for f in faults if f[2] in ("word_line_open", "dac_7_1", "dac_7_0", "data_short")]
        if not whole:
            return super().layer(name, inp, faults)
        col, ho, wo = self.columns(name, inp)
        M, a_q = self.M[name], self.aq[name]
        out = np.zeros((col.shape[0], M.shape[1]), np.float32)
        for a, ra in enumerate(range(0, M.shape[0], 128)):
            X, Mr = col[:, ra:ra + 128], M[ra:ra + 128]
            y = X @ Mr
            for a_, j, f, _ in whole:
                if a_ != a:
                    continue
                b = slice(j // 128 * 128, min(j // 128 * 128 + 128, M.shape[1]))
                if f == "data_short":
                    j2 = j + 1 if j % 16 < 15 and j + 1 < M.shape[1] else j - 1
                    y[:, j] = y[:, j2] = 0.5 * (y[:, j] + y[:, j2])
                    continue
                i = (7 * j + 3) % X.shape[1]                                  # the row of the fault in the tile of column j
                x = X[:, i]
                if f == "word_line_open":
                    dx = -x
                elif name == "conv1":
                    c = np.rint(127.0 * x / a_q).astype(np.int64)             # signed inputs of the first layer: the sign bit
                    dx = ((np.where(c >= 0, c - 128, c) if f == "dac_7_1" else np.where(c < 0, c + 128, c)) - c) / 127.0 * a_q
                else:
                    c = np.rint(255.0 * x / a_q).astype(np.int64)
                    dx = ((c | 128 if f == "dac_7_1" else c & 127) - c) / 255.0 * a_q
                y[:, b] += dx.astype(np.float32)[:, None] * Mr[i, b]
            out += self.digitized(y, self.q[name][a])
        return self.shape(name, out, ho, wo)


def net_job(seed, prep, e141c, e14, e142):
    net = TiledNet(prep, e141c, e14, seed)
    idx = net.acc_idx[:e142.net_images]
    out = {}
    for v in NET_FAULTS:
        fl = None if v == "none" else e141.tile_faults(net, v, e14)
        out[v] = np.concatenate([net.forward(net14.images(net.T, net.R, idx[i:i + e14.batch]), fl).argmax(axis=1)
                                 for i in range(0, len(idx), e14.batch)]).astype(np.int8)
    return out


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def worker(arg):
    kind, b, e15, e151c, e14, e141c, e142, run_dir = arg
    run_dir = Path(run_dir)
    out = run_dir / "records" / f"{kind}_{b}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    if kind == "dev":
        rec = dev_job(b, np.load(run_dir / "partial" / "prep_dev.npz"), e15, e14, E9Config(), e142)
    elif kind == "block":
        rec = block_job(b, np.load(run_dir / "partial" / "prep.npz"), read_limits(), e15, e151c, e14, E9Config(), e142)
    else:
        rec = net_job(b, np.load(run_dir / "partial" / "aq.npz"), e141c, e14, e142)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def read_limits():
    out = np.zeros((len(SPREADS), len(OFFSETS4), 2))
    with open(ROOT / LIMITS, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["read"] == "state":
                out[SPREADS.index(r["spread"]), OFFSETS4.index(r["offset"])] = float(r["running_sum"]), float(r["sum_of_squares"])
    return out


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables(run_dir, e, nd, nb, seeds):
    dev = np.concatenate([np.load(run_dir / "records" / f"dev_{b}.npz")["compare"].reshape(-1, len(RENEWAL)) for b in range(nd)])
    lim = np.quantile(dev, 1.0 - e.alpha_renewal / len(RENEWAL), axis=0)
    write = net14.write_csv
    write(run_dir / "renewal_limits.csv", [{"comparison": n, "limit": float(v), "arrays": len(dev)} for n, v in zip(RENEWAL, lim)])
    Z = [dict(np.load(run_dir / "records" / f"block_{b}.npz")) for b in range(nb)]
    bt = e15m.Boot(nb, dataclasses.replace(E15Config(), seed_base=e.seed_base, n_boot=e.n_boot, level=e.level))
    n, k0 = 1001, 100
    share = lambda v: (bt.W @ v.reshape(nb, -1).mean(axis=1)) / bt.W.sum(axis=1)  # noqa: E731
    rows_h, rows, keep = [], [], {}
    for ti, t in enumerate(e.t):
        H, mk = [], []
        for ri in range(len(RULES)):
            h = e15m.hist([e15m.as_codes(z["healthy"][ri, ti], "mr") for z in Z], n)
            H.append(h)
            mk.append(e15m.exact(bt.W @ h, e.alpha_window))
        flag = np.stack([z["compare"][ti] > lim for z in Z])                  # blocks x draws x (1 + faults) x comparisons
        zero = np.stack([z["zero"][ti] > e.zero_steps for z in Z])
        found = flag.any(axis=-1) | zero
        r = {"t_rel": t}
        for ri, name in enumerate(RULES):
            a = bt.ci(e15m.share(bt.W @ H[ri], np.full(len(bt.W), k0), np.zeros(len(bt.W))))
            r.update({f"window_rate_{name}": a[0], f"window_rate_{name}_lo": a[1], f"window_rate_{name}_hi": a[2]})
        a = bt.ci(share(found[:, :, 0].astype(float)))
        r.update({"renewal_rate": a[0], "renewal_rate_lo": a[1], "renewal_rate_hi": a[2]})
        r.update({f"renewal_rate_{c}": float(flag[:, :, 0, ci].mean()) for ci, c in enumerate(RENEWAL)})
        per = np.array([((z["healthy"][RULES.index(MAIN), ti] >= 1.0).mean(axis=1) >= e.persistent).mean() for z in Z])
        a = bt.ci((bt.W @ per) / bt.W.sum(axis=1))
        r.update({"persistent_groups": a[0], "persistent_groups_lo": a[1], "persistent_groups_hi": a[2]})
        keep[("none", t)] = {"renewal": share(found[:, :, 0].astype(float))}
        rows_h.append(r)
        for fi, f in enumerate(FAULTS):
            r = {"fault": f, "t_rel": t, "inferences_changed": float(np.mean([z["changed"][ti, :, fi].mean() for z in Z]))}
            use, after = {}, None
            for ri, name in enumerate(RULES):
                for part in ("faulty", "absorbed"):
                    G = bt.W @ e15m.hist([e15m.as_codes(z[part][ri, ti][..., fi], "mr") for z in Z], n)
                    v = e15m.share(G, *mk[ri])
                    a = bt.ci(v)
                    tag = f"{'in_use' if part == 'faulty' else 'after_renewal'}_{name}"
                    r.update({tag: a[0], tag + "_lo": a[1], tag + "_hi": a[2]})
                    if part == "faulty":
                        use[name] = v
                    elif name == MAIN:
                        after = v
            seen = np.stack([(z["faulty"][RULES.index(MAIN), ti][..., fi] >= 1.0).mean(axis=1) >= e.persistent for z in Z])     # limits of t0
            ren = share(found[:, :, fi + 1].astype(float))
            either = share((found[:, :, fi + 1] | seen).astype(float))
            for tag, v in (("renewal", ren), ("persistent", share(seen.astype(float))), ("either", either)):
                a = bt.ci(v)
                r.update({tag: a[0], tag + "_lo": a[1], tag + "_hi": a[2]})
            r.update({f"renewal_{c}": float(flag[:, :, fi + 1, ci].mean()) for ci, c in enumerate(RENEWAL)})
            r["renewal_zero"] = float(zero[:, :, fi + 1].mean())
            rows.append(r)
            keep[(f, t)] = {"windows": use[MAIN], "after": after, "persistent": share(seen.astype(float)), "renewal": ren, "either": either}
    write(run_dir / "healthy.csv", rows_h)
    write(run_dir / "faults.csv", rows)
    y = np.load(DATA / "test_set.npz")["y"]
    acc = net14.splits(E14Config(), len(y))[2][:e.net_images]
    P = [np.load(run_dir / "records" / f"net_{s}.npz") for s in seeds]
    ib = np.random.default_rng(np.random.SeedSequence([e.seed_base, 13])).integers(0, len(acc), (e.n_boot, len(acc)))
    rows_a = []
    for v in NET_FAULTS:
        ok, ref = np.stack([p[v] == y[acc] for p in P]).astype(int), np.stack([p["none"] == y[acc] for p in P]).astype(int)
        dif = (ref - ok).sum(axis=0)
        q = np.quantile(dif[ib].sum(axis=1), [0.025, 0.975]) / (len(P) * len(acc))
        rows_a.append({"fault": v, "accuracy": float(ok.mean()), "accuracy_min": float(ok.mean(axis=1).min()), "accuracy_max": float(ok.mean(axis=1).max()),
                       "loss": float(dif.sum() / (len(P) * len(acc))), "loss_lo": float(q[0]), "loss_hi": float(q[1])})
    write(run_dir / "accuracy.csv", rows_a)
    tp = e.t_primary
    at, K_ = f"t/t0 = {tp:g}", lambda f, what: keep[(f, tp)][what]  # noqa: E731
    line, word = "data_line_open", "word_line_open"
    claims = [("P1", f"arrays without a fault reported at a renewal, minus 0.01, {at}", K_("none", "renewal") - e.alpha_renewal),
              ("P2", f"{line}: reported at the renewal minus persistently reported in use, {at}", K_(line, "renewal") - K_(line, "persistent")),
              ("P3", f"{line}: windows reported after a renewal with the fault minus before it, {at}", K_(line, "after") - K_(line, "windows")),
              ("P4", f"{word}: windows reported in use, minus 0.01, {at}", K_(word, "windows") - e.alpha_window),
              ("P5", f"{word}: reported at the renewal, minus arrays without a fault, {at}", K_(word, "renewal") - K_("none", "renewal")),
              ("P6", f"adc_5_1: reported in use or at the renewal minus persistently in use, {at}", K_("adc_5_1", "either") - K_("adc_5_1", "persistent"))]
    p = [bt.test(v) for _, _, v in claims]
    prim = []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        est, lo, hi = bt.ci(v)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": p_, "p_holm": ph})
    write(run_dir / "primary.csv", prim)
    return rows_h, rows, rows_a, prim


def compare_e151(run_dir, nb, e):
    """R0: the windows at t0 against the records of E15.1, healthy groups and the faults in common."""
    src = (ROOT / LIMITS).parent / "records"
    if not (src / "fresh_0.npz").exists():
        return None
    ri = [[r_[0] for r_ in RULES151].index(n) for n in RULES]
    pairs = [(FAULTS.index(f), FAULTS15.index(f)) for f in FAULTS if f in FAULTS15]
    tot = bad = 0
    for b in range(nb):
        mine, ref = np.load(run_dir / "records" / f"block_{b}.npz"), np.load(src / f"fresh_{b}.npz")
        for x, y in ((mine["healthy"][:, 0], ref["healthy"][0][ri, 0, :e.draws]),
                     (mine["faulty"][:, 0][..., [i for i, _ in pairs]], ref["faulty"][0][ri, 0, :e.draws][..., [j for _, j in pairs]])):
            tot, bad = tot + x.size, bad + int((x != y).sum())
    return tot, bad


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E14.2")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e15, e151c, e14, e141c, e = E15Config(), E151Config(), E14Config(), E141Config(), E142Config()
    if args.smoke:
        e15 = dataclasses.replace(e15, seed_base=20261249, eval_runs=(2, 1000))
        e151c = dataclasses.replace(e151c, seed_base=20261247)
        e14 = dataclasses.replace(e14, blocks_per_layer=1)
        e = dataclasses.replace(e, seed_base=20261246, t=(1.0, 1e4), draws=2, net_seeds=(0,), net_images=100, n_boot=200)
    inputs = [ROOT / "experiments" / n for n in (
        "E14.2/E14_2_faults.py", "E14.2/E14_2_config.py", "E14.2/E14_2_protocol.md", "E14.2/independent/e142_check.py",
        "E15.1/E15_1_group_spread.py", "E15.1/E15_1_config.py", "E15/E15_rule_design.py", "E15/E15_config.py",
        "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py", "E14/E14_workload.py", "E14/E14_config.py",
        "E11/E11_false_alarm_control.py", "E10/E10_detection_bound.py", "E9/E9_measured_statistics.py", "E9/E9_config.py",
        "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")] + [ROOT / LIMITS]
    h0 = net14.file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    bad = [n for n, s in INPUT_SHA256.items()
           if not (DATA / n).exists() or hashlib.sha256((DATA / n).read_bytes()).hexdigest() != s]
    if (missing and not args.smoke) or bad:
        print("E14.2: inputs missing or changed: " + ", ".join(missing + bad), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_2": dataclasses.asdict(e), "e15_1": dataclasses.asdict(e151c), "e15": dataclasses.asdict(e15),
                                  "e14_1": dataclasses.asdict(e141c), "e14": dataclasses.asdict(e14), "faults": FAULTS, "rules": RULES, "main": MAIN,
                                  "renewal": RENEWAL, "net_faults": NET_FAULTS, "limits": LIMITS, "smoke": args.smoke}))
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
        log.info("%s run %s starting (smoke=%s, %d faults, %d ages, %d network runs)", EXP, runstamp, args.smoke, len(FAULTS), len(e.t), len(e.net_seeds))
        snap = io_utils.config_snapshot(e, vars(args), {"runstamp": runstamp, "plan": plan,
                                                        "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    pj = run_dir / "partial" / "prep.json"
    if not pj.exists():
        dev, dmeta = e15m.prepare(0, e15, e14)
        np.savez(run_dir / "partial" / "prep_dev.npz", **dev)
        fresh, fmeta = (dev, dmeta) if args.smoke else e151.prepare(e151c, e14, e15)
        np.savez(run_dir / "partial" / "prep.npz", **fresh)
        W, T, R = net14.load_inputs(e141c.network)
        specs = net14.layer_specs(W)
        aq = net14.dac_scales(W, {n: net14.as_matrix(W[sp[0]]) for n, sp in specs.items()}, specs, T, R, net14.splits(e14, len(T["y"]))[0], e14)
        np.savez(run_dir / "partial" / "aq.npz", aq=np.array([aq[n] for n in specs]))
        pj.write_text(json.dumps({"dev": dmeta["blocks"], "blocks": fmeta["blocks"]}), encoding="utf-8")
        log.info("inputs ready: %d development blocks, %d blocks (%.0f s)", len(dmeta["blocks"]), len(fmeta["blocks"]), time.perf_counter() - t0)
    meta = json.loads(pj.read_text(encoding="utf-8"))
    nd, nb = len(meta["dev"]), len(meta["blocks"])
    jobs = [("net", s) for s in e.net_seeds] + [("dev", b) for b in range(nd)] + [("block", b) for b in range(nb)]
    with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
        for i, (tag, sec) in enumerate(pool.imap_unordered(worker, [(k_, b, e15, e151c, e14, e141c, e, str(run_dir)) for k_, b in jobs])):
            if (i + 1) % 10 == 0 or i + 1 == len(jobs) or tag.startswith("net"):
                log.info("job %s done (%.0f s); %d of %d, %.0f s since the start", tag, sec, i + 1, len(jobs), time.perf_counter() - t0)
    rows_h, rows, rows_a, prim = tables(run_dir, e, nd, nb, e.net_seeds)
    again = block_job(0, np.load(run_dir / "partial" / "prep.npz"), read_limits(), e15, e151c, e14, E9Config(), e)
    old = np.load(run_dir / "records" / "block_0.npz")
    log.info("R2: block 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    if not args.smoke:
        r0 = compare_e151(run_dir, nb, e)
        log.info("R0: windows at t0 against E15.1's records: %s", "records of E15.1 not here" if r0 is None else f"{r0[0]} window values, {r0[1]} differ")
    for r in rows_h:
        log.info("no fault, t/t0 %g: windows reported %.4f, arrays reported at a renewal %.4f (%.4f to %.4f)", r["t_rel"], r[f"window_rate_{MAIN}"],
                 r["renewal_rate"], r["renewal_rate_lo"], r["renewal_rate_hi"])
    for r in rows:
        if r["t_rel"] == e.t_primary:
            log.info("%s: windows in use %.3f (rows %.3f), persistently %.3f, next renewal %.3f, either %.3f, windows after that renewal %.3f", r["fault"],
                     r[f"in_use_{MAIN}"], r["in_use_rows_shrunk"], r["persistent"], r["renewal"], r["either"], r[f"after_renewal_{MAIN}"])
    for r in rows_a:
        log.info("network, one fault in every tile, %s: accuracy %.4f, loss %+.4f (%+.4f to %+.4f)", r["fault"], r["accuracy"], r["loss"], r["loss_lo"], r["loss_hi"])
    for p_ in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p_["id"], p_["claim"], p_["estimate"], p_["lo"], p_["hi"], p_["p"], p_["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, runstamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
