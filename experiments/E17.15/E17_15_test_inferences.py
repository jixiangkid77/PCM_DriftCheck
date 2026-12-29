#!/usr/bin/env python3
"""E17.15: the band with fewer test inferences at t0 and at every renewal; faults that are present at a renewal or since t0; and a check of the outputs of the
test inferences against their products with the stored weights. Both networks.

Run from the project root:

    python experiments/E17.15/E17_15_test_inferences.py              (full run)
    python experiments/E17.15/E17_15_test_inferences.py --smoke      (pipeline check: every tenth tile, two chips)
    python experiments/E17.15/E17_15_test_inferences.py --resume results/E17.15/<runstamp>

Needs the runs named in the configuration. Outputs per run: results/E17.15/<runstamp>/{config.json, rates.csv, detection.csv, nine.csv, check.csv, primary.csv,
records/*.npz}, logs/E17.15/E17.15_<runstamp>.log.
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

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E14_2_config import FAULTS as FAULTS_34, E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_4_renewal_interval as e184  # noqa: E402
from E17_15_config import E172_RUN, E176_RUN, E179_RUN, E17_RUN, E18_RUN, NUMBERS, SHARES, WHEN, WIDTHS, E1715Config  # noqa: E402

EXP, C18, NETS = "E17.15", E18Config(), ("resnet", "vit")
CORR = {a[0]: a[2] for a in ARMS}[MAIN_ARM]
_S = {}


# ---------------------------------------------------------------------------
# arrays
# ---------------------------------------------------------------------------

def group(A, X, S, f, fp, cd, ck):
    """Inputs and output codes of the group of the fault f, 16 data columns and the checksum column (E17's group() gives only the sum of the data columns)."""
    g, m = fp["g"], A.m
    cg, kg = cd[:, g * m:(g + 1) * m].copy(), ck[:, g:g + 1].copy()
    if f.startswith("adc_"):
        cg[:, fp["j1"]] = e141.stuck_code(cg[:, fp["j1"]], *map(int, f.split("_")[1:]))
        return cg, kg
    cols = np.r_[g * m:(g + 1) * m, A.C + g]
    on = {"data_line_open": [fp["j1"]], "data_pair_open": [fp["j1"]], "data_group8_stuck": sorted(set(fp["j8"])), "checksum_line_open": [m], "checksum_device_stuck": [m]}[f]
    y = X @ (S["Rp"] - S["Rn"])[:, cols[on]]
    if f == "data_pair_open":
        y[:] = 0.0
    elif f.endswith("line_open"):
        y[:, 0] -= X @ (S["Rp"] if fp["pol"] == 0 else -S["Rn"])[:, cols[on[0]]]
    else:
        for i, j in zip(fp["i8"], fp["j8"]) if f == "data_group8_stuck" else [(fp["i1"], m)]:
            y[:, on.index(j)] += X[:, i] * (float(net14.far(A.arr["gt_p"][i, cols[j]], A.g_min)) - S["Rp"][i, cols[j]])
    if on == [m]:
        return cg, e141.codes(y, A.q * A.stp, A.e.adc_bits_ck)
    cg[:, on] = e141.codes(y, A.q, A.e.adc_bits_data)
    return cg, kg


class Side:
    """Arrays, inputs and records of one network."""

    def __init__(self, net, D, dev, use, plan):
        self.net, self.D, self.blocks, (self.e17c, self.e15, self.e14) = net, D, {0: dev, 1: use}, plan
        self.chips = {0: self.e17c.dev_chips if net == "resnet" else C18.dev_chips, 1: 16 if net == "resnet" else C18.chips}
        self.full, self.o = (255.0, band.OFFSETS.index("p1")) if net == "resnet" else (127.0, e184.O)

    def source(self, d):
        """Run and chip number of the d-th chip of the evaluation."""
        return (ROOT / (E172_RUN if d < 8 else E176_RUN), 8 + d) if self.net == "resnet" else (ROOT / E18_RUN, d)

    def array(self, s, b, d):
        """The array, its stored inputs per age, the generators of its renewals, the fault sites."""
        blk, e14, e15 = self.blocks[s][b], self.e14, self.e15
        if self.net == "resnet":
            run, c = (ROOT / E17_RUN, d) if s == 0 else self.source(d)
            P, X0 = np.load(run / "partial" / f"{'chip' if s else 'dev'}_{c}.npz"), np.load(ROOT / E17_RUN / "partial" / "design.npz")[f"{'use' if s else 'dev'}{b}"] / 255.0
            W = self.D.V[blk[0]][blk[1]:blk[1] + 128, blk[2]:blk[2] + blk[3]]
            A, seed = e17.Array(W, X0, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([self.e17c.seed_base, 1, s, b, c])), self.e17c.seed_base
            rng = lambda i: np.random.SeedSequence([seed, 2, s, b, c, i])  # noqa: E731
        else:
            c, seed = d, C18.seed_base
            P, chip = np.load(ROOT / E18_RUN / "partial" / f"{'use' if s else 'dev'}_{c}.npz"), e18.Chip(self.D, MODELS[C18.model], (seed, 9, s, c), blk[0])
            A, W = e18.Array(chip, blk, e15, e14, E9Config(), np.random.SeedSequence([seed, 8, s, b, c, 0])), self.D.V[blk[0]][blk[1]:blk[1] + 128, blk[2]:blk[2] + blk[3]]
            rng = lambda i: np.random.SeedSequence([seed, 8, s, b, c, 1 + i])  # noqa: E731
        W = np.asarray(W, np.float64) * (1.0 - e14.g_min)
        A.exact = np.concatenate([W, A.lam * W.reshape(A.R, A.K, A.m).sum(axis=2)], axis=1)            # products that the columns stand for
        fp = e142m.sites(b, c, A.R, A.K, A.m, *[dataclasses.replace(k(), seed_base=seed) for k in (E151Config, E142Config)])
        return A, lambda part, i: P[f"{part}_{i}_{b}"] / self.full, rng, fp

    def renew(self, A, i, t, Xs):
        """The renewal at half the age t, with its two read states."""
        states, read, n = [], A.read, self.e15.n_learn
        A.read = lambda age: states.append(read(age)) or states[-1]
        if self.net == "resnet":
            k = e17.renewal(A, max(t / 2.0, 1.0), Xs[:n], Xs[n:], CORR)
        else:
            A.state(1 + 2 * i)
            k = A.renew_timed(max(t / 2.0, 1.0), None, Xs[n:], C18.corr)
        A.read = read
        return k, states

    def factor(self, X, A):
        return X.sum(axis=1) / A.p.sum() if self.net == "resnet" else e18.factor(X, A.p, e184.O)


def tested(S, A, k, states, Xt, fp):
    """One renewal: per number of test inferences the mean square of every group and the largest error of its columns over the median of the columns of the
    same kind; the same for the group with every fault that is present; the residual of the probe with it."""
    m, K, C = A.m, A.K, A.C
    lsb, a = np.r_[np.full(C, A.q), np.full(K, A.q * A.stp)], S.factor(Xt, A)
    res = lambda cg, kg: kg * (A.q * A.stp) - A.lam * A.q * cg.reshape(len(cg), -1, m).sum(axis=2)  # noqa: E731
    probe, test = [A.healthy(X, R, False)[2:4] for X, R in ((A.p[None], states[0]), (Xt, states[1]))]
    ref = np.abs(A.p @ A.exact[:, :C]).sum()
    size = np.abs(probe[0][0] * A.q)

    y0, exact = np.concatenate(test, axis=1).astype(float), Xt @ A.exact

    def errors(kappa, y):
        e2 = np.cumsum((kappa * y * lsb - exact) ** 2, axis=0)
        return np.stack([np.sqrt(e2[n - 1] / n) for n in NUMBERS])                                    # numbers x columns

    def level(e):
        """Per group the largest error of its columns, each over the median of its kind."""
        z = np.concatenate([e[:, :C] / np.median(e[:, :C], axis=1, keepdims=True), e[:, C:] / np.median(e[:, C:], axis=1, keepdims=True)], axis=1)
        return np.maximum(z[:, :C].reshape(len(e), K, m).max(axis=2), z[:, C:])
    squares = lambda r, P: np.stack([v[n - 1] / n for v in [np.cumsum((r - a[:, None] * P) ** 2, axis=0)] for n in NUMBERS])  # noqa: E731
    out = {"ms": squares(res(*test), k["P"]), "level": level(errors(ref / size.sum(), y0))}
    if fp is None:
        return out
    g, cols, F = fp["g"], np.r_[fp["g"] * m:(fp["g"] + 1) * m, C + fp["g"]], {k_: [] for k_ in ("ms_f", "level_f", "P_f")}
    for f in FAULTS:
        c0, c1 = group(A, A.p[None], states[0], f, fp, *probe), group(A, Xt, states[1], f, fp, *test)
        P = res(*c0)[0]
        y = y0.copy()
        y[:, cols] = np.concatenate(c1, axis=1)
        e = errors(ref / (size.sum() - size[cols[:m]].sum() + np.abs(c0[0][0] * A.q).sum()), y)       # the factor of the tile sees the fault too
        F["ms_f"].append(squares(res(*c1), P)[:, 0])
        F["level_f"].append(level(e)[:, g])
        F["P_f"].append(P[0])
    return {**out, **{n: np.stack(v, axis=-1) for n, v in F.items()}}


def tile_job(net, s, b, chips, e):
    """All chips of a tile. In the transformer also the windows in use with a fault that was there at the last renewal, over the width of t0."""
    S, out, ages, w = _S[net], [], e.t if s else (1.0,), _S[net].e15.window
    for d in range(chips):
        A, X, rng, fp = S.array(s, b, d)
        one, s0 = [], None
        for i, t in enumerate(ages):
            A.rng = np.random.default_rng(rng(i))
            Xs = X("store", i)
            k, states = S.renew(A, i, t, Xs)
            r = tested(S, A, k, states, Xs[S.e15.n_learn:], fp if s else None)
            if s and net == "vit":
                s0 = band.shrunk(k["all"][S.o]) if s0 is None else s0
                A.state(2 + 2 * i)
                R, x = A.read(t), X("use", i)
                _, _, cd, ck, _ = A.healthy(x, R, False)
                a, r["before"] = S.factor(x, A), np.zeros((math.prod(S.e15.eval_runs) // w, len(FAULTS), 2), np.float32)
                for fi, f in enumerate(FAULTS):
                    x_, cg, sg = A.group(x, R, f, fp, cd, ck, None)
                    r["before"][:, fi] = e17.three(((cg - sg)[:, 0] - a * r["P_f"][fi])[:, None] / s0[fp["g"]], w)[:, 0, :2]
            one.append(r)
        out.append({n: np.stack([r[n] for r in one]) for n in one[0]})
    rec = {n: np.stack([o[n] for o in out], axis=1) for n in out[0]}                                 # ages x chips x ..
    return {**rec, "group": np.array([S.array(s, b, d)[3]["g"] for d in range(chips)])} if s else rec


def worker(arg):
    net, s, b, chips, e, run_dir = arg
    out = run_dir / "records" / f"{net}_{'use' if s else 'dev'}_{b}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = tile_job(net, s, b, chips, e)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def records(S, b, nc):
    """Windows over the width of t0 of the earlier runs, healthy, with a fault after the last renewal and (ResNet-18) one that was there at it; mean squares; law."""
    if S.net == "vit":
        z = np.load(ROOT / E18_RUN / "records" / f"use_{b}.npz")
        return {k: z[k][S.o][:, :nc] for k in ("healthy", "faulty", "ms", "rho")}
    Z = [np.load(ROOT / r / "records" / f"tile_{b}.npz") for r in (E172_RUN, E176_RUN)]
    out = {k: np.concatenate([z[k][S.o] for z in Z], axis=1)[:, :nc] for k in ("healthy", "faulty", "ms")}
    out["healthy"], out["faulty"] = out["healthy"][..., :2], out["faulty"][..., :2]
    out["rho"] = np.concatenate([z["rho"][S.o, 1] for z in Z], axis=1)[:, :nc]
    z = np.load(ROOT / E179_RUN / "renewal" / "records" / f"tile_{b}.npz")
    out["before"], out["ms_before"] = z["faulty"][2][:, :nc][..., [FAULTS_34.index(f) for f in FAULTS], :], z["ms"][:, :nc, [FAULTS_34.index(f) for f in FAULTS]]
    return out


def tables(run_dir, S, ids, nc, e, J, log):
    rows, V, off = {k: [] for k in ("rates", "detection", "nine", "check")}, {}, {}
    for net, s in S.items():
        dev, use = s.blocks[0], s.blocks[1]
        if net == "resnet":
            T = e17.Tables(ROOT / E17_RUN, dataclasses.replace(s.e17c, n_boot=e.n_boot), s.e15, {"dev": dev, "use": use}, J["tiles"], J["checks"])
            ui, ai = e17.NAMES.index("p1_shrunk"), [a[0] for a in ARMS].index(MAIN_ARM)
            cal = [np.load(ROOT / E17_RUN / "records" / f"cal_{b}.npz")["cal"][ai, ui][..., :2] for b in range(len(dev))]
        else:
            T = e184.Tables(s.D, dev, use, e, s.e14)
            cal = [np.load(ROOT / E18_RUN / "records" / f"dev_{b}.npz")["healthy"][s.o, 0] for b in range(len(dev))]
        on, k = ids[net], NETS.index(net)
        T.su, T.tile_w = T.su[on], T.tile_w[on]
        T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, k, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, k, 1])
        keep = [i for i, x in enumerate(T.stages) if x in set(T.su)]
        T.stages, T.stage_w = [T.stages[i] for i in keep], T.stage_w[keep] / T.stage_w[keep].sum()
        N0 = [np.load(run_dir / "records" / f"{net}_dev_{b}.npz") for b in range(len(dev))]
        N1 = [np.load(run_dir / "records" / f"{net}_use_{b}.npz") for b in on]
        old = [records(s, b, nc[net]) for b in on]
        off[net] = [max(float(np.abs(n["ms"][:, :, 0] / o["ms"] - 1).max()) for n, o in zip(N1, old))]
        put = lambda name, key, v, col: rows[name].append({"network": net, **key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731,B023

        def limits(ni):
            """Limits from the development arrays whose widths were set with this number of test inferences."""
            out = {x: np.full((len(T.Wd), len(on), 3), np.inf) for x in SHARES}                       # noqa: B023
            for p in T.stages:                                                                        # noqa: B023
                at = np.nonzero(T.sd == p)[0]                                                         # noqa: B023
                x, own = [], []
                for b in at:
                    r = band.shrunk(N0[b]["ms"][0, :, 0]) / band.shrunk(N0[b]["ms"][0, :, ni])         # noqa: B023   chips x groups
                    x.append(e1710.scaled(cal[b].astype(float), np.broadcast_to(r[:, None], cal[b].shape[:-1])).reshape(-1, 2))                                    # noqa: B023
                    own.append(np.full(len(x[-1]), b))
                x, own = np.concatenate(x), np.concatenate(own)
                for name, a in SHARES.items():
                    for q in (0, 1):
                        out[name][:, T.su == p, q] = e17.weighted_quantile(x[:, q], own, T.Wd, 1.0 - a)[:, None]                                                  # noqa: B023
            return out
        width0 = lambda n, ni: band.shrunk(n["ms"][0, :, ni])  # noqa: E731   chips x groups
        for ni, number in enumerate(NUMBERS):
            L = limits(ni)
            for ti, t in enumerate(e.t):
                for w in WIDTHS:
                    H, F, grow = [], [], []
                    for n, o in zip(N1, old):
                        v = o["rho"][ti][:, None] if w == "law" else np.median(np.sqrt(n["ms"][ti, :, ni] / n["ms"][0, :, ni]), axis=1, keepdims=True)
                        q = width0(n, 0) / (width0(n, ni) * v)
                        g = np.take_along_axis(q, n["group"][:, None], axis=1)
                        H.append(e1710.scaled(o["healthy"][ti], np.broadcast_to(q[:, None], o["healthy"][ti].shape[:-1])))
                        F.append(e1710.scaled(o["faulty"][ti], np.broadcast_to(g[..., None], o["faulty"][ti].shape[:-1])))
                        grow.append(v)
                    e1710.evaluate(T, L, H, F, e, put, {"inferences": number, "fault_present": "after", "width": w, "t_rel": t}, V)
                    if ni or t == 1.0:
                        continue
                    for when in WHEN[1:]:                                                             # 256 test inferences
                        B = []
                        for n, o in zip(N1, old):
                            x = n["before"][ti] if net == "vit" else o["before"][ti - 1]              # windows over the healthy width of t0 with the centre of the probe that has the fault
                            g, c = n["group"], np.arange(len(n["group"]))
                            m0, m1 = [np.repeat(n["ms"][i, :, 0][:, None], len(FAULTS), axis=1) for i in (0, ti)]                                             # chips x faults x groups
                            m1[c, :, g] = n["ms_f"][ti, :, 0]
                            if when == "since_t0":
                                m0[c, :, g] = n["ms_f"][0, :, 0]
                            v = np.repeat(o["rho"][ti][:, None], len(FAULTS), axis=1) if w == "law" else np.median(np.sqrt(m1 / m0), axis=2)
                            q = width0(n, 0)[c, g][:, None] / (band.shrunk(m0)[c, :, g] * v)
                            B.append(e1710.scaled(x, np.broadcast_to(q[:, None], x.shape[:-1])))
                        e1710.evaluate(T, L, H, B, e, lambda name, key, v, col: put(name, key, v, col) if name != "rates" else None, {"inferences": number, "fault_present": when, "width": w, "t_rel": t}, V)  # noqa: B023
        # the check of the test inferences at a renewal
        for ni, number in enumerate(NUMBERS):
            tol = np.empty((len(T.Wd), len(on)))
            for p in T.stages:
                at = np.nonzero(T.sd == p)[0]
                tol[:, T.su == p] = e17.weighted_quantile(np.concatenate([N0[b]["level"][0, :, ni].ravel() for b in at]), np.concatenate([np.full(N0[b]["level"][0, :, ni].size, b) for b in at]), T.Wd, 1.0 - e.alpha_check)[:, None]
            for ti, t in enumerate(e.t):
                h = np.stack([(n["level"][ti, :, ni].ravel()[None] > tol[:, [j]]).mean(axis=1) for j, n in enumerate(N1)], axis=1)
                key, V[net, number, t, "healthy"] = {"inferences": number, "t_rel": t}, T.by_stage(h) @ T.stage_w
                put("check", {**key, "groups": "healthy"}, V[net, number, t, "healthy"], "failed")
                f = np.stack([(n["level_f"][ti, :, ni][None] > tol[:, j, None, None]).mean(axis=1) for j, n in enumerate(N1)], axis=1)                       # replicates x tiles x faults
                D = [T.average(f[..., i], "tiles") for i in range(len(FAULTS))]
                for name, v in zip(FAULTS, D):
                    put("check", {**key, "groups": name}, v, "failed")
                V[net, number, t, "nine_check"] = np.mean([D[FAULTS.index(x)] for x in e17.HARM], axis=0)
                put("check", {**key, "groups": "nine"}, V[net, number, t, "nine_check"], "failed")
        for key in [x for x in V if len(x) == 6]:                                                     # number, when, width, age, limits, quantity
            V[(net, *key)] = V.pop(key)
        if net == "resnet":
            off[net].append(max(float(np.abs(n["ms_f"][1:, :, 0] / np.take_along_axis(o["ms_before"], np.broadcast_to(n["group"][None, :, None, None], (*o["ms_before"].shape[:3], 1)), axis=3)[..., 0] - 1).max()) for n, o in zip(N1, old)))
        log.info("tables: %s", net)
    log.info("R0: mean squares of the test inferences against the earlier runs, largest relative difference: %s", "; ".join(f"{k} " + ", ".join(f"{x:.1e}" for x in v) for k, v in off.items()))
    p, few = e.t_primary, e.n_few
    claims = [(f"{net}: healthy windows, law, limits quarter, {few} test inferences minus 256", V[net, few, "after", "law", p, "quarter", "rate"] - V[net, 256, "after", "law", p, "quarter", "rate"]) for net in S]
    claims += [(f"{net}: nine faults at 1 % of the healthy windows, law, {few} test inferences minus 256", V[net, few, "after", "law", p, "matched", "nine"] - V[net, 256, "after", "law", p, "matched", "nine"]) for net in S]
    claims += [(f"{net}: nine faults present at a renewal found by the check of its 256 test inferences, minus {e.claim:g}", V[net, 256, p, "nine_check"] - e.claim) for net in S]
    rows["primary"] = e1710.claims_table(claims, e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.15")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = dataclasses.replace(E1715Config(), n_boot=100 if args.smoke else 1000)
    runs = [ROOT / r for r in (E17_RUN, E172_RUN, E176_RUN, E179_RUN, E18_RUN)]
    plan3 = plan17(runs[0])
    own = ("E17.15/E17_15_test_inferences.py", "E17.15/E17_15_config.py", "E17.15/E17_15_protocol.md", "E17.15/independent/e1715_check.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.10/E17_10_renewal_interval.py",
           "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py", "E14.4/E14_4_costly_faults.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs] + [runs[0] / "partial" / "design.npz", runs[0] / "partial" / "blocks.json"] + [p for r in runs[1:3] for p in sorted((r / "partial").glob("chip_*.npz"))]
                           + [p for r in runs[1:3] + runs[4:] for p in sorted((r / "records").glob("*.npz"))] + sorted((runs[3] / "renewal" / "records").glob("*.npz")) + sorted((runs[0] / "partial").glob("dev_*.npz"))
                           + sorted((runs[0] / "records").glob("cal_*.npz")) + sorted((runs[4] / "partial").glob("use_*.npz")) + sorted((runs[4] / "partial").glob("dev_*.npz")) + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values():
        print("E17.15: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_15": dataclasses.asdict(e), "e18": dataclasses.asdict(C18), "corr": CORR, "runs": [E17_RUN, E172_RUN, E176_RUN, E179_RUN, E18_RUN], "numbers": NUMBERS, "widths": WIDTHS, "when": WHEN, "shares": SHARES, "faults": FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(NUMBERS)} numbers of test inferences, {len(e.t)} ages, both networks")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((runs[0] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    e18._LIB = e18.compiled()
    e17c, e15, e14 = plan3
    D17, D18 = e17.Design(e17c, e14, e15), e18.Design(C18, e14, e15)
    band._D, e18._D = D17, D18
    dev18, use18 = D18.tiles()
    _S.update({"resnet": Side("resnet", D17, [tuple(b) for b in J["blocks"]["dev"]], [tuple(b) for b in J["blocks"]["use"]], plan3), "vit": Side("vit", D18, dev18, use18, plan3)})
    ids = {n: [b for b in range(len(s.blocks[1])) if not args.smoke or b % 10 == 0] for n, s in _S.items()}
    nc = {n: 2 if args.smoke else s.chips[1] for n, s in _S.items()}
    log.info("networks ready: %s (%.0f s)", ", ".join(f"{len(ids[n])} tiles x {nc[n]} chips, {len(s.blocks[0])} development tiles x {s.chips[0]} of the {n}" for n, s in _S.items()), time.perf_counter() - t0)
    pooled([(n, 0, b, s.chips[0], e, run_dir) for n, s in _S.items() for b in range(len(s.blocks[0]))] + [(n, 1, b, nc[n], e, run_dir) for n in _S for b in ids[n]], e, log, t0, worker)
    a, b = tile_job("vit", 1, ids["vit"][0], 1, e), np.load(run_dir / "records" / f"vit_use_{ids['vit'][0]}.npz")
    log.info("R2: one array of the transformer computed again, every record equal: %s", all(np.array_equal(a[k], b[k][:, :1] if k != "group" else b[k][:1]) for k in b))
    for name, rows in tables(run_dir, _S, ids, nc, e, J, log).items():
        for r in rows:
            if name == "primary" or (name == "nine" and r["t_rel"] == e.t_primary and r["limits"] != "full" and r["inferences"] in (256, 32)) or (name == "check" and r["groups"] in ("healthy", "nine")) or (name == "rates" and r["part"] == "network" and r["limits"] == "quarter"):
                log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
