#!/usr/bin/env python3
"""E17.20: which of the 34 fault classes the reads of a renewal find, every row alone and 32 test inferences, in both networks, with ideal converters and with
noise in every conversion, one read of a row or the mean of several; and the band in the transformer for all of these classes.

Run from the project root:

    python experiments/E17.20/E17_20_renewal_reads.py              (full run)
    python experiments/E17.20/E17_20_renewal_reads.py --smoke      (pipeline check: every tenth tile, two chips)
    python experiments/E17.20/E17_20_renewal_reads.py --resume results/E17.20/<runstamp>

Needs the runs named in the configuration. Outputs per run: results/E17.20/<runstamp>/{config.json, limits.csv, healthy.csv, reads.csv, band.csv, primary.csv,
records/*.npz}, logs/E17.20/E17.20_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E10_config import E10Config  # noqa: E402
from E10_detection_bound import Measured, Tables as LawTables  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E14_6_row_reads import gains  # noqa: E402
from E15_config import FAULTS as FAULTS15  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
import E17_15_test_inferences as e1715  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_4_renewal_interval as e184  # noqa: E402
from E18_5_row_faults import broken  # noqa: E402
from E17_20_config import (ARMS, COMPARED, E1715_RUN, E1718_RUN, E172_RUN, E176_RUN, E179_RUN, E17_RUN, E18_RUN, FAULTS, NINE, ROWS, SHARE, VALUES, WHEN,  # noqa: E402
                           ZERO_READS, E1720Config)

EXP, NETS = "E17.20", e1715.NETS
CASES = (None,) + FAULTS
_S, _TAB, _LIM = {}, None, {}


# ---------------------------------------------------------------------------
# one array with a fault
# ---------------------------------------------------------------------------

def inputs_of(A, X, f, fp, signed):
    """The inputs as the array gets them if the input register of the row is faulty."""
    if f is None or not f.startswith("dac_"):
        return X, f
    X, i, (b, v) = X.copy(), fp["i1"], map(int, f.split("_")[1:])
    if signed:
        X[:, i] = broken(np.rint(127.0 * X[:, i]), f) / 127.0
    else:
        c = np.rint(255.0 * X[:, i]).astype(np.int64)
        X[:, i] = (c | (1 << b) if v else c & ~(1 << b)) / 255.0
    return X, None


def view(A, f, fp, **more):
    """What the functions of E14.2 need of an array."""
    return SimpleNamespace(fault=f, fp=fp, m=A.m, C=A.C, R=A.R, q=A.q, stp=A.stp, e=A.e, far=lambda i, a: float(net14.far(A.arr["gt_p"][i, a], A.g_min)), **more)


def outputs(A, X, S, f, fp, signed):
    """Outputs of all columns with the fault, before the conversion (E14.2)."""
    X, g = inputs_of(A, X, f, fp, signed)
    return e142m.Array.outputs(view(A, g, fp), X, S)


def convert(A, y, f, fp):
    """Codes of the outputs y, with the fault if it is one of the converters."""
    return np.concatenate(e142m.Array.convert(view(A, f, fp, outputs=lambda X, S: y), None, None, False, None), axis=1)


class Renewal:
    """The reads of one renewal: the probe, the test inferences, every row alone and the zero input."""

    def __init__(self, A, states, Xt, signed, sizes, gen):
        self.A, self.S, self.Xt, self.signed, self.sizes = A, states, Xt, signed, sizes
        C, K, R = A.C, A.K, A.R
        self.lsb, self.T, n = np.r_[np.full(C, A.q), np.full(K, A.q * A.stp)], A.exact, C + K
        self.ref, self.unit = float(np.abs(A.p @ self.T[:, :C]).sum()), e142m.unit_rows(self.T[:, :C])
        self.noise = {"probe": gen.standard_normal((1, n)), "test": gen.standard_normal((len(Xt), n)) if Xt is not None else None, "zero": gen.standard_normal((ZERO_READS, n)),
                      "rows": gen.standard_normal((1 + signed, max(a[2] for a in ARMS), R, n), dtype=np.float32)}

    def values(self, f, fp):
        """Arms x (row, cell, column, zero), and arms x groups: largest error of a column in the test inferences over its size."""
        A, C, (Sp, St, Sr), E = self.A, self.A.C, self.S, np.eye(self.A.R)
        yp = outputs(A, A.p[None], Sp, f, fp, self.signed)
        yr = [outputs(A, s * E, Sr, f, fp, self.signed) for s in ((1.0, -1.0) if self.signed else (1.0,))]
        yz = outputs(A, np.zeros((1, A.R)), Sr, f, fp, self.signed)
        yt = outputs(A, self.Xt, St, f, fp, self.signed) if self.Xt is not None else None
        V, L = np.zeros((len(ARMS), len(VALUES))), np.zeros((len(ARMS), A.K))
        for ai, (_, sd, reads) in enumerate(ARMS):
            u = sd * A.q
            size = float(np.abs(convert(A, yp + u * self.noise["probe"], f, fp)[0, :C] * A.q).sum())
            h = self.ref / size if size else 1.0
            D = []
            for si, y in enumerate(yr):
                if sd:
                    z = np.mean([convert(A, y + u * self.noise["rows"][si, r], f, fp) for r in range(reads)], axis=0)
                else:
                    z = convert(A, y, f, fp)
                D.append((1.0 - 2.0 * si) * h * z * self.lsb - self.T)
            row = max(gains(d[:, :C], self.T[:, :C]).max() for d in D)
            d = sum(D) / len(D)
            rms = np.sqrt((d[:, :C] ** 2).mean())
            z = convert(A, np.repeat(yz, ZERO_READS, axis=0) + u * self.noise["zero"], f, fp)[:, :C].mean(axis=0)
            V[ai] = row, np.abs(d).max() / rms, np.sqrt((d ** 2).mean(axis=0).max()) / rms, np.abs(self.unit @ z).max()
            if yt is not None:
                e = np.sqrt(((h * convert(A, yt + u * self.noise["test"], f, fp) * self.lsb - self.Xt @ self.T) ** 2).mean(axis=0))
                s = self.sizes[ai]
                L[ai] = np.maximum(e[:C].reshape(A.K, A.m).max(axis=1) / s[0], e[C:] / s[1])
        return V, L


def law_sizes(A, X, t, g_min):
    """Error of a column in the test inferences X by the variance law, over the data and over the checksum columns (E17.18), with the noise of the conversions."""
    V, C = np.clip(A.exact / (1.0 - g_min), -1.0, 1.0), A.C
    h, ve = (np.interp(V, _TAB.v, x) for x in _TAB.at(t))
    kappa = np.abs(A.p @ A.exact[:, :C]).sum() / np.abs(A.p @ h[:, :C]).sum()
    lsb = np.r_[np.full(C, A.q), np.full(A.K, A.q * A.stp)]
    e2 = ((X @ (kappa * h - A.exact)) ** 2 + kappa ** 2 * ((X * X) @ ve)).mean(axis=0) + (kappa * lsb) ** 2 / 12.0
    return np.sqrt(np.array([[e2[:C].mean(), e2[C:].mean()] for _ in ARMS]) + np.array([(kappa * a[1] * A.q) ** 2 for a in ARMS])[:, None])


def fresh(A, rng, t):
    """A read state of its own."""
    A.rng, A.given = rng, rng.standard_normal((2, A.R, A.C))
    return A.read(t)


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def tile_job(net, b, chips, e):
    """All chips of a tile: values of the row reads and levels of the test inferences without and with every fault; in the transformer also the share of the
    windows in use in which the band reports the group."""
    S, ni, signed, w = _S[net], NETS.index(net), net == "vit", _S[net].e15.window
    nw, n_t = math.prod(S.e15.eval_runs) // w, len(e.t)
    out = {"values": np.zeros((n_t, chips, len(CASES), len(ARMS), len(VALUES)), np.float32), "level": np.zeros((n_t, chips, len(CASES), len(ARMS)), np.float32), "level_any": np.zeros((n_t, chips, len(CASES), len(ARMS)), np.float32)}
    if signed:
        old, L = e1715.records(S, b, chips), _LIM[b]
        out.update(windows=np.zeros((n_t, chips, len(CASES), len(WHEN)), np.int32), away=np.zeros(1))
    for d in range(chips):
        A, X, rng, fp = S.array(1, b, d)
        for i, t in enumerate(e.t):
            A.rng = np.random.default_rng(rng(i))
            Xs, t1 = X("store", i), max(t / 2.0, 1.0)
            k, states = S.renew(A, i, t, Xs)
            Xt = Xs[S.e15.n_learn:][:e.n_test]
            key = [ni, b, d, i]
            if signed:                                                                               # the state in use is read before the row reads take the generator of the array
                A.state(2 + 2 * i)
                use = A.read(t)
            Q = Renewal(A, [*states, fresh(A, np.random.default_rng(np.random.SeedSequence([e.seed_base, 1, *key])), t1)], Xt, signed, law_sizes(A, Xt, t1, S.e14.g_min), np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, *key])))
            for ci, f in enumerate(CASES):
                out["values"][i, d, ci], lv = Q.values(f, fp)
                out["level"][i, d, ci], out["level_any"][i, d, ci] = lv[:, fp["g"]], lv.max(axis=1)
            if not signed:
                continue
            Z, g = X("use", i), slice(fp["g"], fp["g"] + 1)
            cd, ck = A.healthy(Z, use, False)[2:4]
            pd, pk = A.healthy(A.p[None], states[0], False)[2:4]
            a, s0, rho = S.factor(Z, A), band.shrunk(old["ms"][0, d])[g], float(old["rho"][i, d])
            for ci, f in enumerate(CASES):
                def residual(x, R, cd, ck):  # noqa: B023
                    x, f_ = inputs_of(A, x, f, fp, True)  # noqa: B023
                    _, c, s = A.group(x, R, f_ or "none", fp, cd, ck, None)  # noqa: B023
                    return x, (c - s)[:, 0]
                x, r = residual(Z, use, cd, ck)
                centre = residual(A.p[None], states[0], pd, pk)[1]
                a_ = S.factor(x, A) if f and f.startswith("dac_") else a
                for wi, P in enumerate((k["P"][g], centre)):
                    v = e17.three(((r - a_ * P) / s0)[:, None], w)[:, 0, :2]
                    out["windows"][i, d, ci, wi] = ((v[:, 0] > L[0] * rho) | (v[:, 1] > L[1] * rho * rho)).sum()
                    if wi == 0 and f in FAULTS15:
                        out["away"][0] = max(out["away"][0], float(np.abs(v - old["faulty"][i, d, :, FAULTS15.index(f)]).max()))
    return {**out, "group": np.array([S.array(1, b, d)[3]["g"] for d in range(chips)]), "n_windows": np.array(nw)}


def dev_job(net, b, chips, e):
    """A development tile: levels of the 32 test inferences at t0 on its chips (chips x groups x arms), and the row reads of new arrays (draws x ages x arms x values)."""
    S, ni, signed = _S[net], NETS.index(net), net == "vit"
    level = []
    for d in range(chips):
        A, X, rng, _ = S.array(0, b, d)
        A.rng = np.random.default_rng(rng(0))
        Xs = X("store", 0)
        _, states = S.renew(A, 0, 1.0, Xs)
        Xt = Xs[S.e15.n_learn:][:e.n_test]
        Q = Renewal(A, [*states, states[0]], Xt, signed, law_sizes(A, Xt, 1.0, S.e14.g_min), np.random.default_rng(np.random.SeedSequence([e.seed_base, 5, ni, b, d])))
        level.append(Q.values(None, None)[1].T)
    V, (A0, *_), blk = np.zeros((e.dev_draws, len(e.t), len(ARMS), len(VALUES)), np.float32), S.array(0, b, 0), S.blocks[0][b]
    W = S.D.V[blk[0]][blk[1]:blk[1] + 128, blk[2]:blk[2] + blk[3]]
    for d in range(e.dev_draws):
        A = e17.Array(W, np.ones((1, 128)), MODELS[S.e14.model], S.e15, S.e14, E9Config(), np.random.SeedSequence([e.seed_base, 3, ni, b, d]))
        A.q, A.p, A.exact = A0.q, A0.p, A0.exact
        for i, t in enumerate(e.t):
            r, t1 = np.random.default_rng(np.random.SeedSequence([e.seed_base, 4, ni, b, d, i])), max(t / 2.0, 1.0)
            A.rng = r
            V[d, i] = Renewal(A, [A.read(t1), None, A.read(t1)], None, signed, None, r).values(None, None)[0]
    return {"level": np.stack(level), "values": V}


def worker(arg):
    kind, net, b, chips, e, run_dir = arg
    out = run_dir / "records" / f"{net}_{kind}_{b}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = {"use": tile_job, "dev": dev_job}[kind](net, b, chips, e)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def parts(net, on, e, J):
    """Tiles, their weights and their replicates as in E17.15, for the evaluated tiles `on`; windows of the development arrays over their width (transformer)."""
    s, cal = _S[net], None
    dev, use = s.blocks[0], s.blocks[1]
    if net == "resnet":
        T = e17.Tables(ROOT / E17_RUN, dataclasses.replace(s.e17c, n_boot=e.n_boot), s.e15, {"dev": dev, "use": use}, J["tiles"], J["checks"])
    else:
        T = e184.Tables(s.D, dev, use, e, s.e14)
        cal = [n[s.o, 0] for n in T.N]
    T.su, T.tile_w = T.su[on], T.tile_w[on]
    T.Wd, T.Wu = (e17.resamples(v, e.n_boot, [e.seed_base, 11, NETS.index(net), i]) for i, v in enumerate((T.sd, T.su)))
    T.stages = [x for x in T.stages if x in set(T.su)]
    return T, cal


def band_limits(T, cal):
    """Limits of the band per evaluated tile: the smallest value with at least 1 - SHARE of the windows of the kind up to it."""
    L = np.zeros((len(T.su), 2))
    for p in T.stages:
        for j in (0, 1):
            v = np.concatenate([cal[i][..., j].ravel() for i in np.nonzero(T.sd == p)[0]])
            L[T.su == p, j] = e17.weighted_quantile(v, np.zeros(v.size, int), np.ones((1, 1), int), 1.0 - SHARE)[0]
    return L


def tables(run_dir, ids, e, J, log):
    rows, V = {k: [] for k in ("limits", "healthy", "reads", "band")}, {}
    put = lambda name, v: dict(zip((name, "lo", "hi"), e17.interval(v, e.level)))  # noqa: E731
    for net, on in ids.items():
        T, _ = parts(net, on, e, J)
        N0, N1 = [np.load(run_dir / "records" / f"{net}_dev_{b}.npz") for b in range(len(T.sd))], [dict(np.load(run_dir / "records" / f"{net}_use_{b}.npz")) for b in on]
        average = lambda x: (T.Wu @ (T.tile_w * x) if x.ndim == 1 else (T.Wu * T.tile_w * x).sum(axis=1)) / (T.Wu @ T.tile_w)  # noqa: E731,B023   replicates
        n_rep = len(T.Wd)
        for ai, (arm, _, reads) in enumerate(ARMS):
            key = {"network": net, "converters": arm, "reads_per_row": reads}
            tol = {}
            for p in T.stages:
                at = np.nonzero(T.sd == p)[0]
                own = np.concatenate([np.full(N0[b]["level"][..., ai].size, b) for b in at])
                tol[p] = e17.weighted_quantile(np.concatenate([N0[b]["level"][..., ai].ravel() for b in at]), own, T.Wd, 1.0 - e.alpha_check)
            for ti, t in enumerate(e.t):
                hit = {c: np.zeros((n_rep, len(on), len(CASES)), np.float32) for c in COMPARED + VALUES}
                for p in T.stages:
                    at = np.nonzero(T.sd == p)[0]
                    x = np.concatenate([N0[b]["values"][:, ti, ai] for b in at])
                    own = np.repeat(at, e.dev_draws)
                    lim = np.stack([e17.weighted_quantile(x[:, j], own, T.Wd, 1.0 - e.alpha_rows / 3.0) for j in range(3)] + [np.full(n_rep, e.zero_limit)], axis=1)
                    rows["limits"].append({**key, "part": p, "t_rel": t, "arrays": len(x), **{v: float(lim[0, j]) for j, v in enumerate(VALUES)}, "groups": int(sum(N0[b]["level"][..., ai].size for b in at)), "tolerance": float(tol[p][0])})
                    for j in np.nonzero(T.su == p)[0]:
                        n = N1[j]
                        above = n["values"][ti, None, :, :, ai] > lim[:, None, None].astype(np.float32)                                                                  # replicates x chips x cases x values
                        lv = np.concatenate([n["level_any"][ti, :, :1, ai], n["level"][ti, :, 1:, ai]], axis=1)                                                         # without a fault any group, else the group of the fault
                        rows_, inf = above.any(axis=-1), lv[None] > tol[p][:, None, None].astype(np.float32)
                        for name, h in [("rows", rows_), ("inferences", inf), ("both", rows_ | inf)] + [(v, above[..., i]) for i, v in enumerate(VALUES)]:
                            hit[name][:, j] = h.mean(axis=1)
                for name, h in hit.items():
                    for ci, f in enumerate(CASES):
                        v = V[net, ai, ti, name, f] = average(h[..., ci])
                        rows["reads" if f else "healthy"].append({**key, "t_rel": t, "compared": name, **({"fault": f} if f else {}), **put("arrays", v)})
                    V[net, ai, ti, name, "nine"] = v = np.mean([V[net, ai, ti, name, f] for f in NINE], axis=0)
                    rows["reads"].append({**key, "t_rel": t, "compared": name, "fault": "nine", **put("arrays", v)})
        if net == "vit":
            nw = int(N1[0]["n_windows"])
            for wi, when in enumerate(WHEN):
                for ti, t in enumerate(e.t):
                    x = np.stack([n["windows"][ti, :, :, wi].mean(axis=0) / nw for n in N1])                                                                              # tiles x cases
                    for ci, f in enumerate(CASES):
                        V["band", when, ti, f] = average(x[:, ci])
                        rows["band"].append({"network": net, "fault_present": when, "t_rel": t, "fault": f or "none", **put("group_windows", V["band", when, ti, f])})
                    rows["band"].append({"network": net, "fault_present": when, "t_rel": t, "fault": "nine", **put("group_windows", np.mean([V["band", when, ti, f] for f in NINE], axis=0))})
            log.info("R0: windows with the faults of E15 after the renewal against E18, largest difference %.1e", max(float(n["away"][0]) for n in N1))
        Z = [np.load(ROOT / E1718_RUN / "records" / f"{net}_use_{b}.npz") for b in on]                                                                                   # the same levels with ideal converters
        nc = N1[0]["level"].shape[1]
        a = max(float(np.abs(n["level_any"][:, :, 0, 0] / z["level"][2, :, :nc, 1].max(axis=-1) - 1).max()) for n, z in zip(N1, Z))
        c = max(float(np.abs(n["level"][:, np.arange(nc), 1 + FAULTS.index(f), 0] / z["level_f"][3, :, :nc, 1, fi][:, np.arange(nc), n["group"]] - 1).max()) for n, z in zip(N1, Z) for fi, f in enumerate(FAULTS15))
        log.info("R0: %s, levels of the 32 test inferences with ideal converters against E17.18, without a fault and with one in a group, largest relative difference %.1e and %.1e", net, a, c)
    tp, at, one = e.t.index(e.t_primary), f"t/t0 = {e.t_primary:g}", "data_device_stuck"
    claims = [(f"{net}: arrays with one stuck device found by the row reads, noise of one step, mean of 16 reads minus one read, {at}", V[net, 3, tp, "rows", one] - V[net, 1, tp, "rows", one]) for net in ids]
    claims += [(f"{net}: nine faults of a column found by both, noise of one step, one read, {at}, minus {e.found:g}", V[net, 1, tp, "both", "nine"] - e.found) for net in ids]
    claims += [(f"{net}: arrays with one stuck device found by the row reads, ideal converters, {at}, minus {e.found_one:g}", V[net, 0, tp, "rows", one] - e.found_one) for net in ids]
    rows["primary"] = e1710.claims_table(claims, e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def main() -> int:
    global _TAB
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.20")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = dataclasses.replace(E1720Config(), **({"n_boot": 100, "dev_draws": 4} if args.smoke else {}))
    runs = [ROOT / r for r in (E17_RUN, E172_RUN, E176_RUN, E18_RUN, E179_RUN, E1715_RUN, E1718_RUN)]
    plan3 = plan17(runs[0])
    own = ("E17.20/E17_20_renewal_reads.py", "E17.20/E17_20_config.py", "E17.20/E17_20_protocol.md", "E17.20/independent/e1720_check.py", "E17.15/E17_15_test_inferences.py", "E17.15/E17_15_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py",
           "E17.10/E17_10_renewal_interval.py", "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py", "E18.5/E18_5_row_faults.py", "E14.6/E14_6_row_reads.py", "E14.6/E14_6_config.py",
           "E14.4/E14_4_costly_faults.py", "E10/E10_detection_bound.py", "E10/E10_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs] + [runs[0] / "partial" / "design.npz", runs[0] / "partial" / "blocks.json"]
                           + [p for r in runs[1:3] for p in sorted((r / "partial").glob("chip_*.npz"))] + [p for r in (*runs[1:4], runs[6]) for p in sorted((r / "records").glob("*.npz"))] + sorted((runs[4] / "renewal" / "records").glob("*.npz"))
                           + sorted((runs[0] / "partial").glob("dev_*.npz")) + sorted((runs[3] / "partial").glob("use_*.npz")) + sorted((runs[3] / "partial").glob("dev_*.npz")) + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")] + [ROOT / "data" / "E14" / "weights_hwa.npz"])
    if None in h0.values() and not args.smoke:
        print("E17.20: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_20": {k: v for k, v in dataclasses.asdict(e).items() if k != "workers"}, "e18": dataclasses.asdict(e1715.C18), "corr": e1715.CORR, "runs": [str(r.relative_to(ROOT)) for r in runs], "faults": FAULTS, "rows": ROWS, "nine": NINE, "arms": ARMS, "values": VALUES,
                                  "compared": COMPARED, "when": WHEN, "zero_reads": ZERO_READS, "share": SHARE, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(FAULTS)} faults, {len(e.t)} ages, {len(ARMS)} converter models, both networks")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((runs[0] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    e18._LIB = e18.compiled()
    e17c, e15, e14 = plan3
    D17, D18 = e17.Design(e17c, e14, e15), e18.Design(e1715.C18, e14, e15)
    band._D, e18._D = D17, D18
    e10 = E10Config()
    _TAB = LawTables(Measured(MODELS[e14.model], e14.g_min, e10, read=True), e10)
    for t in e.t:
        _TAB.at(max(t / 2.0, 1.0))
    dev18, use18 = D18.tiles()
    _S.update({"resnet": e1715.Side("resnet", D17, [tuple(b) for b in J["blocks"]["dev"]], [tuple(b) for b in J["blocks"]["use"]], plan3), "vit": e1715.Side("vit", D18, dev18, use18, plan3)})
    ids = {n: [b for b in range(len(s.blocks[1])) if not args.smoke or b % 10 == 0] for n, s in _S.items()}
    nc = {n: 2 if args.smoke else s.chips[1] for n, s in _S.items()}
    _LIM.update(zip(ids["vit"], band_limits(*parts("vit", ids["vit"], dataclasses.replace(e, n_boot=1), J))))
    log.info("networks ready: %s (%.0f s)", ", ".join(f"{len(ids[n])} tiles x {nc[n]} chips, {len(s.blocks[0])} development tiles x {s.chips[0]} of the {n}" for n, s in _S.items()), time.perf_counter() - t0)
    pooled([("dev", n, b, s.chips[0], e, run_dir) for n, s in _S.items() for b in range(len(s.blocks[0]))] + [("use", n, b, nc[n], e, run_dir) for n in _S for b in ids[n]], e, log, t0, worker)
    a, b = tile_job("vit", ids["vit"][0], nc["vit"], e), np.load(run_dir / "records" / f"vit_use_{ids['vit'][0]}.npz")
    log.info("R2: one tile of the transformer computed again, every record equal: %s", all(np.array_equal(a[k], b[k]) for k in b))
    rows = tables(run_dir, ids, e, J, log)
    for name, x in rows.items():
        for r in x:
            if name == "primary" or (name == "healthy" and r["compared"] in COMPARED) or (name == "reads" and r["compared"] == "both" and r["t_rel"] == e.t_primary) or (name == "band" and r["t_rel"] == e.t_primary):
                log.info("%s: %s", name, ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
