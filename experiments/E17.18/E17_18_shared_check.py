#!/usr/bin/env python3
"""E17.18: the outputs of the test inferences against their products when a converter that serves many columns fails, with the error of a column over the
median of its tile, over that of t0 and over the one that the variance law gives; and the band for the same faults. Both networks.

Run from the project root:

    python experiments/E17.18/E17_18_shared_check.py              (full run)
    python experiments/E17.18/E17_18_shared_check.py --smoke      (pipeline check: every tenth tile, two chips)
    python experiments/E17.18/E17_18_shared_check.py --resume results/E17.18/<runstamp>

Needs the runs named in the configuration. Outputs per run: results/E17.18/<runstamp>/{config.json, check.csv, groups.csv, size.csv, band.csv, primary.csv,
records/*.npz}, logs/E17.18/E17.18_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E10_config import E10Config  # noqa: E402
from E10_detection_bound import Measured, Tables as LawTables  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E17_8_config import BITS, CASES as SHARED, MEANS  # noqa: E402
import E17_8_shared_converter as e178  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
import E17_15_test_inferences as e1715  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_4_renewal_interval as e184  # noqa: E402
from E17_18_config import E1713_RUN, E1715_RUN, E172_RUN, E176_RUN, E178_RUN, E179_RUN, E17_RUN, E18_RUN, FORMS, NUMBERS, SHARE, WHEN, WIDTHS, E1718Config  # noqa: E402

EXP, NETS = "E17.18", e1715.NETS
ONE = tuple(("one", f) for f in FAULTS)                                                              # a fault of one group, the case of E17.15
CASES = ONE + SHARED
LEVELS = (("tile", None), ("first", "before"), ("first", "since_t0"), ("law", None))                 # what the levels with a fault are kept for
_S, _TAB, _LIM = {}, None, {}


# ---------------------------------------------------------------------------
# one array
# ---------------------------------------------------------------------------

def converted(A, y, cd, ck, case, groups, j1):
    """Codes with the fault in the converter that serves the columns of the case in these groups (E17.8). y: outputs of the data columns before the conversion."""
    where, f = case
    cd, ck = cd.copy(), ck.copy()
    if where == "checksum":
        b, v = map(int, f.split("_")[1:])
        u = ck[:, groups] & 1023
        u = (u | (1 << b)) if v else (u & ~(1 << b))
        ck[:, groups] = np.where(u > 511, u - 1024, u)
        return cd, ck
    cols = (np.asarray(groups)[:, None] * A.m + (np.arange(A.m) if where == "tile" else np.array([j1]))).ravel()
    if f.startswith("adc_"):
        cd[:, cols] = e141.stuck_code(cd[:, cols], *map(int, f.split("_")[1:]))
    elif f == "data_dead":
        cd[:, cols] = 0
    else:
        z = y[:, cols] + int(f.split("_")[1]) * A.q if f.startswith("offset_") else y[:, cols] * (1.0 - int(f.split("_")[1]) / 100.0)
        cd[:, cols] = e141.codes(z, A.q, A.e.adc_bits_data)
    return cd, ck


def with_fault(A, read, case, fp, groups):
    """Codes of a read (inputs, state, outputs of the data columns, codes) with the fault."""
    X, S, y, cd, ck = read
    if case[0] != "one":
        return converted(A, y, cd, ck, case, groups, fp["j1"])
    cg, kg = e1715.group(A, X, S, case[1], fp, cd, ck)
    cd, ck, g = cd.copy(), ck.copy(), fp["g"]
    cd[:, g * A.m:(g + 1) * A.m], ck[:, g:g + 1] = cg, kg
    return cd, ck


def law_size(A, X, t, dev_tables, g_min):
    """Root mean square of the error of a column at the age t over the inputs X from the variance law, over the data columns and over the checksum columns of
    the tile: per number of test inferences x 2."""
    V, C = np.clip(A.exact / (1.0 - g_min), -1.0, 1.0), A.C
    h, ve = (np.interp(V, dev_tables.v, x) for x in dev_tables.at(t))
    kappa = np.abs(A.p @ A.exact[:, :C]).sum() / np.abs(A.p @ h[:, :C]).sum()
    lsb = np.r_[np.full(C, A.q), np.full(A.K, A.q * A.stp)]
    e2 = np.cumsum((X @ (kappa * h - A.exact)) ** 2 + kappa ** 2 * ((X * X) @ ve), axis=0)
    e2 = np.stack([e2[n - 1] / n for n in NUMBERS]) + (kappa * lsb) ** 2 / 12.0
    return np.sqrt(np.stack([e2[:, :C].mean(axis=1), e2[:, C:].mean(axis=1)], axis=1))


class Check:
    """Errors of the columns in the test inferences of one renewal."""

    def __init__(self, A, Xt):
        self.A, self.exact, self.lsb = A, Xt @ A.exact, np.r_[np.full(A.C, A.q), np.full(A.K, A.q * A.stp)]
        self.ref, self.c = np.abs(A.p @ A.exact[:, :A.C]).sum(), self.at(self.exact ** 2)

    @staticmethod
    def at(v):
        s = np.cumsum(v, axis=0)
        return np.stack([s[n - 1] / n for n in NUMBERS])

    def errors(self, probe, test):
        """Numbers x columns. One factor for the tile from the codes of the probe, 1 if every one of them is 0."""
        size, y = float(np.abs(probe[0][0] * self.A.q).sum()), np.concatenate(test, axis=1) * self.lsb
        k = self.ref / size if size else 1.0
        return np.sqrt(np.maximum(k * k * self.at(y * y) - 2.0 * k * self.at(y * self.exact) + self.c, 0.0))

    def median(self, e):
        return np.stack([np.median(e[:, :self.A.C], axis=1), np.median(e[:, self.A.C:], axis=1)], axis=1)

    def level(self, e, size):
        """Per group the largest error of its data columns and that of its checksum column, each over the size of its kind; the larger one."""
        A = self.A
        return np.maximum(e[:, :A.C].reshape(len(e), A.K, A.m).max(axis=2) / size[:, :1], e[:, A.C:] / size[:, 1:])


def tile_job(net, s, b, chips, e):
    """All chips of a tile: levels of the check without and with every fault, sizes, mean squares of the test inferences with a shared converter that fails,
    and how many windows in use the band then reports."""
    S, ages, out = _S[net], e.t if s else (1.0,), []
    e14, e15 = S.e14, S.e15
    old = e1715.records(S, b, chips) if s else None
    for d in range(chips):
        A, X, rng, fp = S.array(s, b, d)
        C, K, every = A.C, A.K, np.arange(A.K)
        r = {"level": np.zeros((len(FORMS), len(ages), len(NUMBERS), K)), "size": np.zeros((2, len(ages), len(NUMBERS), 2))}
        if s:
            r.update({"level_f": np.zeros((len(LEVELS), len(ages), len(NUMBERS), len(CASES), K), np.float32), "level_g": np.zeros((len(FORMS), len(NUMBERS), 2, len(BITS), K, K), np.float32),
                      "ms_f": np.zeros((len(ages), len(SHARED), K)), "reported": np.zeros((len(WIDTHS), 1 + len(WHEN), len(ages) - 1, len(SHARED), 2), np.int32)})
            s0 = band.shrunk(old["ms"][0, d])
        first = {}                                                                                   # sizes of t0 with a fault that is there since t0
        for i, t in enumerate(ages):
            A.rng = np.random.default_rng(rng(i))
            Xs = X("store", i)
            k, states = S.renew(A, i, t, Xs)
            Xt = Xs[e15.n_learn:]
            reads = [(Z, R, Z @ (R["Rp"] - R["Rn"])[:, :C], *A.healthy(Z, R, False)[2:4]) for Z, R in ((A.p[None], states[0]), (Xt, states[1]))]
            Q, law = Check(A, Xt), law_size(A, Xt, max(t / 2.0, 1.0), _TAB, e14.g_min)
            x = Q.errors(*[z[3:] for z in reads])
            r["size"][:, i] = Q.median(x), law
            grown = r["size"][0, 0] * law / r["size"][1, 0]
            r["level"][:, i] = [Q.level(x, v) for v in (Q.median(x), grown, law)]
            if not s:
                continue
            rows = {}
            for ci, case in enumerate(CASES):
                rows[case] = P, T = [with_fault(A, z, case, fp, every) for z in reads]
                x = Q.errors(P, T)
                m = Q.median(x)
                if i == 0:
                    first[case] = m
                r["level_f"][:, i, :, ci] = [Q.level(x, v) for v in (m, grown, first[case] * law / r["size"][1, 0], law)]
            if t == e.t_primary:
                for li, where in enumerate(("across", "tile")):
                    for bi, f in enumerate(BITS):
                        for n in range(1, K + 1):
                            some = (fp["g"] + np.arange(n)) % K
                            x = Q.errors(*[converted(A, *z[2:], (where, f), some, fp["j1"]) for z in reads])
                            r["level_g"][:, :, li, bi, n - 1] = [Q.level(x, v) for v in (Q.median(x), grown, law)]
            residual = lambda c: c[1] * (A.q * A.stp) - A.sums(c[0])  # noqa: E731
            a = S.factor(Xt, A)[:, None]
            centre = {c: residual(rows[c][0]) for c in SHARED}
            r["ms_f"][i] = [((residual(rows[c][1]) - a * centre[c]) ** 2).mean(axis=0) for c in SHARED]
            if i == 0:
                continue
            if net == "vit":
                A.state(2 + 2 * i)
            R, Z = A.read(t), X("use", i)
            use = Z, R, Z @ (R["Rp"] - R["Rn"])[:, :C], *A.healthy(Z, R, False)[2:4]
            a, L = S.factor(Z, A)[:, None], _LIM[net][b]
            grow = lambda now, then: old["rho"][i, d] if width == "law" else np.median(np.sqrt(now / then))  # noqa: E731,B023
            for ci, case in enumerate(SHARED):
                u = residual(with_fault(A, use, case, fp, every))
                w = [e178.level(e17.three((u - a * v) / s0, e15.window), L) for v in (k["P"], centre[case])]
                now, then, s1 = r["ms_f"][i, ci], r["ms_f"][0, ci], band.shrunk(r["ms_f"][0, ci])
                for wi, width in enumerate(WIDTHS):
                    for vi, hit in enumerate((w[0] / grow(old["ms"][i, d], old["ms"][0, d]) > 1.0, w[1] / grow(now, old["ms"][0, d]) > 1.0, w[1] * s0 / (s1 * grow(now, then)) > 1.0)):
                        r["reported"][wi, vi, i - 1, ci] = hit.sum(), hit.any(axis=1).sum()
        out.append(r)
    axis = {"level": 2, "size": 2, "level_f": 2, "level_g": 1, "ms_f": 1, "reported": 3}              # the chips stand after the ages, or after what comes first
    rec = {n: np.stack([o[n] for o in out], axis=axis[n]) for n in out[0]}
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

def weights(net, on, e, J):
    """Tiles and their weights as in E17.15, for the evaluated tiles `on`; windows of the development arrays over their width."""
    s = _S[net]
    dev, use = s.blocks[0], s.blocks[1]
    if net == "resnet":
        T = e17.Tables(ROOT / E17_RUN, dataclasses.replace(s.e17c, n_boot=e.n_boot), s.e15, {"dev": dev, "use": use}, J["tiles"], J["checks"])
        ai, ui = [a[0] for a in ARMS].index(MAIN_ARM), e17.NAMES.index("p1_shrunk")
        cal = [c[ai, ui][..., :2] for c in T.cal]
    else:
        T = e184.Tables(s.D, dev, use, e, s.e14)
        cal = [n[s.o, 0] for n in T.N]
    T.su, T.tile_w = T.su[on], T.tile_w[on]
    T.Wd, T.Wu = (e17.resamples(v, e.n_boot, [e.seed_base, 11, NETS.index(net), i]) for i, v in enumerate((T.sd, T.su)))
    keep = [i for i, x in enumerate(T.stages) if x in set(T.su)]
    T.stages, T.stage_w = [T.stages[i] for i in keep], T.stage_w[keep] / T.stage_w[keep].sum()
    return T, cal


def limits(T, cal):
    """Limits of the band per evaluated tile, those of the sample: the smallest value with at least 1 - SHARE of the windows of the stage or kind up to it."""
    L = np.zeros((len(T.su), 2))
    for p in T.stages:
        ids = np.nonzero(T.sd == p)[0]
        for j in (0, 1):
            v = np.concatenate([cal[i][..., j].ravel() for i in ids])
            L[T.su == p, j] = e17.weighted_quantile(v, np.zeros(v.size, int), np.ones((1, 1), int), 1.0 - SHARE)[0]
    return L


def names_of(where):
    """Rows of a layout: every fault, and a mean over some of them."""
    faults = [f for w, f in CASES if w == where]
    return [(f, (f,)) for f in faults] + ([("nine", e17.HARM)] if where == "one" else [("bits", x) for w, _, x in MEANS if w == where])


def tables(run_dir, ids, e, J, log):
    rows, V, away = {k: [] for k in ("check", "groups", "size", "band")}, {}, {}
    val = lambda **v: {f"{n}{x}": y for n, z in v.items() for x, y in zip(("", "_lo", "_hi"), e17.interval(z, e.level))}  # noqa: E731
    for net, on in ids.items():
        T, _ = weights(net, on, e, J)
        N0, N1 = [np.load(run_dir / "records" / f"{net}_dev_{b}.npz")["level"] for b in range(len(T.sd))], [dict(np.load(run_dir / "records" / f"{net}_use_{b}.npz")) for b in on]
        for fi, form in enumerate(FORMS):
            for ni, number in enumerate(NUMBERS):
                tol = np.empty((len(T.Wd), len(on)))
                for p in T.stages:
                    at = np.nonzero(T.sd == p)[0]
                    tol[:, T.su == p] = e17.weighted_quantile(np.concatenate([N0[b][fi, 0, :, ni].ravel() for b in at]), np.concatenate([np.full(N0[b][fi, 0, :, ni].size, b) for b in at]), T.Wd, 1.0 - e.alpha_check)[:, None]
                share = lambda x: np.stack([e178.above(v, tol[:, j]) for j, v in enumerate(x)], axis=1)  # noqa: E731,B023   replicates x tiles
                key = {"network": net, "form": form, "inferences": number}
                for ti, t in enumerate(e.t):
                    h = [n["level"][fi, ti, :, ni] for n in N1]                                      # chips x groups
                    V[net, form, number, t, "none"] = v = [T.by_stage(share(x)) @ T.stage_w for x in (h, [x.max(axis=1) for x in h])]
                    rows["check"].append({**key, "fault_present": "none", "t_rel": t, "columns": "none", "fault": "none", **val(groups=v[0], tiles=v[1])})
                    for when in WHEN if t > 1.0 else WHEN[1:]:
                        li = LEVELS.index((form, when if form == "first" else None))
                        for where in ("one", "across", "tile", "checksum"):
                            D = {}
                            for f in [f for w, f in CASES if w == where]:
                                x = [n["level_f"][li, ti, :, ni, CASES.index((where, f))] for n in N1]
                                g = [v[np.arange(len(v)), n["group"]] for v, n in zip(x, N1)] if where == "one" else x
                                D[f] = [T.average(share(v), "tiles") for v in (g, [v.max(axis=1) for v in x])]
                            for name, faults in names_of(where):
                                v = V[net, form, number, t, when, where, name] = [np.mean([D[f][u] for f in faults], axis=0) for u in (0, 1)]
                                rows["check"].append({**key, "fault_present": when, "t_rel": t, "columns": where, "fault": name, **val(groups=v[0], tiles=v[1])})
                for li, where in enumerate(("across", "tile")):                                      # a converter that reaches n of the groups, bits, age of the claims
                    for K in sorted({n["level_g"].shape[-1] for n in N1}):
                        on_ = np.array([n["level_g"].shape[-1] == K for n in N1])
                        for n_ in range(1, K + 1):
                            g, m = np.zeros((len(tol), len(on))), np.zeros((len(tol), len(on)))
                            for j, n in enumerate(N1):
                                if on_[j]:
                                    x = n["level_g"][fi, :, ni, li, :, n_ - 1]                       # chips x bits x groups
                                    at = (n["group"][:, None] + np.arange(n_)) % K
                                    g[:, j], m[:, j] = e178.above(np.take_along_axis(x, np.broadcast_to(at[:, None], (*x.shape[:2], n_)), axis=2), tol[:, j]), e178.above(x.max(axis=2), tol[:, j])
                            w = T.Wu * T.tile_w * on_
                            part = [(w * v).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-12) for v in (g, m)]
                            rows["groups"].append({**key, "columns": where, "groups_per_tile": K, "groups_with_fault": n_, **val(groups=part[0], tiles=part[1])})
        for ni, number in enumerate(NUMBERS):                                                        # errors without a fault: growth, and the law
            for ti, t in enumerate(e.t):
                for ki, kind in enumerate(("data", "checksum")):
                    m, l_ = [np.concatenate([n["size"][q, ti, :, ni, ki] for n in N1]) for q in (0, 1)]
                    m0, l0 = [np.concatenate([n["size"][q, 0, :, ni, ki] for n in N1]) for q in (0, 1)]
                    row = {"network": net, "inferences": number, "t_rel": t, "columns": kind}
                    for name, v in (("over_t0", m / m0), ("over_t0_and_law", m / m0 / (l_ / l0)), ("over_law", m / l_)):
                        row.update({f"{name}_{q}": float(np.quantile(v, q / 100, method="inverted_cdf")) for q in (5, 50, 95)})
                    rows["size"].append(row)
        nw = int(np.prod(_S[net].e15.eval_runs)) // _S[net].e15.window
        for wi, width in enumerate(WIDTHS):                                                          # the band, limits of the sample
            for vi, when in enumerate(("after",) + WHEN):
                for ti, t in enumerate(e.t[1:]):
                    for where in ("across", "tile", "checksum"):
                        for name, faults in names_of(where):
                            v = []
                            for u in (0, 1):
                                x = np.array([np.mean([n["reported"][wi, vi, ti, :, SHARED.index((where, f)), u].mean() for f in faults]) / (nw * (n["level"].shape[-1] if u == 0 else 1)) for n in N1])
                                v.append(T.average(x[None] * np.ones((len(T.Wu), 1)), "tiles"))
                            rows["band"].append({"network": net, "width": width, "fault_present": when, "t_rel": t, "columns": where, "fault": name, **val(group_windows=v[0], tile_windows=v[1])})
        # against the earlier records
        old = [np.load(ROOT / E1715_RUN / "records" / f"{net}_use_{b}.npz") for b in on]
        i15 = [e1715.NUMBERS.index(n) for n in NUMBERS]
        a = max(float(np.abs(n["level"][0] / o["level"][:, :n["level"].shape[2], i15] - 1).max()) for n, o in zip(N1, old))
        b_ = max(float(np.abs(n["level_f"][0, :, :, :, :len(ONE)][:, np.arange(len(n["group"])), ..., n["group"]] / o["level_f"][:, :len(n["group"]), i15].swapaxes(0, 1) - 1).max()) for n, o in zip(N1, old))
        away[net] = [a, b_]
        if net == "resnet":
            c = [np.load(ROOT / E178_RUN / "records" / f"tile_{b}.npz")["ms"] for b in on]
            k = min(8, N1[0]["ms_f"].shape[1])
            away[net].append(max(float(np.abs(n["ms_f"][1:, :k] / o[:, :k] - 1).max()) for n, o in zip(N1, c)))
            differ, total = 0, 0                                                                     # reported windows against the records of E17.13
            for b, n in zip(on, N1):
                z = np.load(ROOT / E1713_RUN / "records" / f"shared_{b}.npz")
                hit = np.unpackbits(z["hit"], count=int(np.prod(z["shape"]))).reshape(z["shape"])[:2, :, :, :n["reported"].shape[3]].astype(bool)                           # widths x when x ages x chips x windows x cases x groups
                for u, v in enumerate((hit.sum(axis=(4, 6)), hit.any(axis=6).sum(axis=4))):
                    differ, total = differ + int(np.abs(v - n["reported"][:, :2, ..., u]).sum()), total + int(v.sum())
            log.info("R0: reports of the band with a shared converter, fault after and before the renewal, against E17.13: %d of %d differ", differ, total)
        log.info("tables: %s", net)
    log.info("R0: levels over the median of the tile against E17.15, without a fault and with one in a group, and (resnet) mean squares with a shared converter against E17.8, largest relative difference: %s",
             "; ".join(f"{k} " + ", ".join(f"{x:.1e}" for x in v) for k, v in away.items()))
    p, few, at = e.t_primary, e.n_few, f"{e.n_few} test inferences, t/t0 = {e.t_primary:g}"
    claims = [(f"{net}: groups found by the check, converter of all checksum columns, stuck bits, {name}, {at}, minus {e.found:g}", V[net, form, few, p, when, "checksum", "bits"][0] - e.found)
              for form, when, name in (("first", "before", "there at the last renewal but not at t0, size of t0"), ("law", "since_t0", "there since t0, size of the law")) for net in ids]
    claims += [(f"{net}: tiles without a fault that fail the check, size of the law, {at}, minus {e.failed:g}", V[net, "law", few, p, "none"][1] - e.failed) for net in ids]
    rows["primary"] = e1710.claims_table(claims, e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def main() -> int:
    global _TAB
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.18")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = dataclasses.replace(E1718Config(), **({"n_boot": 100, "workers": 1} if args.smoke else {}))
    runs = [ROOT / r for r in (E17_RUN, E172_RUN, E176_RUN, E18_RUN, E178_RUN, E179_RUN, E1713_RUN, E1715_RUN)]
    plan3 = plan17(runs[0])
    own = ("E17.18/E17_18_shared_check.py", "E17.18/E17_18_config.py", "E17.18/E17_18_protocol.md", "E17.18/independent/e1718_check.py", "E17.15/E17_15_test_inferences.py", "E17.15/E17_15_config.py", "E17.8/E17_8_shared_converter.py",
           "E17.8/E17_8_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.10/E17_10_renewal_interval.py", "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py",
           "E14.4/E14_4_costly_faults.py", "E10/E10_detection_bound.py", "E10/E10_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs] + [runs[0] / "partial" / "design.npz", runs[0] / "partial" / "blocks.json"]
                           + [p for r in runs[1:3] for p in sorted((r / "partial").glob("chip_*.npz"))] + [p for r in runs[1:5] + runs[6:] for p in sorted((r / "records").glob("*.npz"))] + sorted((runs[5] / "renewal" / "records").glob("*.npz"))
                           + sorted((runs[0] / "partial").glob("dev_*.npz")) + sorted((runs[0] / "records").glob("cal_*.npz")) + sorted((runs[3] / "partial").glob("use_*.npz")) + sorted((runs[3] / "partial").glob("dev_*.npz"))
                           + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values() and not args.smoke:
        print("E17.18: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_18": dataclasses.asdict(e), "e18": dataclasses.asdict(e1715.C18), "corr": e1715.CORR, "runs": [str(r.relative_to(ROOT)) for r in runs], "numbers": NUMBERS, "forms": FORMS, "when": WHEN, "widths": WIDTHS, "share": SHARE,
                                  "cases": CASES, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(FORMS)} forms, {len(CASES)} faults, {len(e.t)} ages, both networks")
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
    for n in _S:
        _LIM[n] = dict(zip(ids[n], limits(*weights(n, ids[n], dataclasses.replace(e, n_boot=1), J))))
    log.info("networks ready: %s (%.0f s)", ", ".join(f"{len(ids[n])} tiles x {nc[n]} chips, {len(s.blocks[0])} development tiles x {s.chips[0]} of the {n}" for n, s in _S.items()), time.perf_counter() - t0)
    pooled([(n, 0, b, s.chips[0], e, run_dir) for n, s in _S.items() for b in range(len(s.blocks[0]))] + [(n, 1, b, nc[n], e, run_dir) for n in _S for b in ids[n]], e, log, t0, worker)
    a, b = tile_job("vit", 1, ids["vit"][0], nc["vit"], e), np.load(run_dir / "records" / f"vit_use_{ids['vit'][0]}.npz")
    log.info("R2: one tile of the transformer computed again, every record equal: %s", all(np.array_equal(a[k], b[k]) for k in b))
    rows = tables(run_dir, ids, e, J, log)
    for name, x in rows.items():
        for r in x:
            if name == "primary" or (name == "check" and r["fault"] in ("none", "nine", "bits") and r["inferences"] == e.n_few and r["t_rel"] == e.t_primary) or (name == "band" and r["fault"] == "bits" and r["t_rel"] == e.t_primary):
                log.info("%s: %s", name, ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
