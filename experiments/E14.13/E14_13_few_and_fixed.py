#!/usr/bin/env python3
"""E14.13: the share of the faults that cost accuracy that is reported when the width of the band comes from 32 test inferences instead of 256, and when it stays at
that of t0 while the centre moves. Both networks.

Run from the project root:

    python experiments/E14.13/E14_13_few_and_fixed.py              (full run)
    python experiments/E14.13/E14_13_few_and_fixed.py --smoke      (pipeline check: every fourth tile, 100 replicates)
    python experiments/E14.13/E14_13_few_and_fixed.py --resume results/E14.13/<runstamp>

Needs the runs named in the configuration. Outputs per run: results/E14.13/<runstamp>/{config.json, coverage.csv, healthy.csv, widths.csv, primary.csv, records/*.npz},
logs/E14.13/E14.13_<runstamp>.log.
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
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
import E14_8_same_devices as e148  # noqa: E402
import E14_11_other_ages as e1411  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E17_10_renewal_interval import claims_table, scaled  # noqa: E402
from E17_15_config import NUMBERS as NUMBERS_15  # noqa: E402
from E18_config import KINDS, E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E14_13_config import E1410_RUN, E1411_RUN, E148_RUN, E1715_RUN, E172_RUN, E176_RUN, E17_RUN, E18_RUN, EQUAL, HARM, NUMBERS, RULES, SHARES, SPANS, E1413Config  # noqa: E402

EXP, C18, E2, NETS, COLUMN = "E14.13", E18Config(), E172Config(), ("resnet", "vit"), e148.COLUMN
NI, P1 = [NUMBERS_15.index(n) for n in NUMBERS], band.OFFSETS.index("p1")
_S, _LAW = {}, None


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

class Layer(e17.Chip):
    """One layer of a chip of E17: its devices and their read states, with the draws of the whole chip."""

    def __init__(self, D, dev, seq, name):
        self.D, self.seq, self.li, g = D, seq, list(D.specs).index(name), D.e14.g_min
        tp, tn = g + (1.0 - g) * np.maximum(D.V[name], 0.0), g + (1.0 - g) * np.maximum(-D.V[name], 0.0)
        xi = np.random.default_rng(np.random.SeedSequence([*seq, 0, self.li])).standard_normal((4,) + tp.shape)
        self.devices, self.shape = [v.astype(np.float32) for v in (dev.program(tp, xi[0]), dev.program(tn, xi[1]), dev.drift_nu(tp, xi[2]), dev.drift_nu(tn, xi[3]))], tp.shape

    def noise(self, role):
        return np.random.default_rng(np.random.SeedSequence([*self.seq, 1, self.li, role])).standard_normal((2,) + self.shape)


class Own(e148.OwnTile):
    """E14.8's tile of a chip, which keeps the statistics of the last inferences."""

    def statistics(self, X, c, s, k, g):
        self.kept = super().statistics(X, c, s, k, g)
        return self.kept


def store_of(net, c, ti, b):
    """The 768 stored inputs of a tile at a renewal, in units of the range."""
    if net == "vit":
        return np.load(ROOT / E18_RUN / "partial" / f"use_{c}.npz")[f"store_{ti}_{b}"] / 127.0
    return np.load(ROOT / (E172_RUN if c < 16 else E176_RUN) / "partial" / f"chip_{c}.npz")[f"store_{ti}_{b}"] / 255.0


def factors(law, X, centre, few):
    """Width of the law over that of t0 at every age, with all stored inputs and with those of the first test inferences."""
    v = np.array([[law.variance(x[on], ti, centre) for ti, x in enumerate(X)] for on in (slice(None), few)])
    return np.sqrt(v / v[:, :1])


def own_job(b, chips, e):
    """ResNet-18, the tile b of the chips on which it has a harmful fault: mean squares of the test inferences with the centre of the probe (chips x ages x numbers x groups)
    and factors of the law (chips x 2 x ages)."""
    S, D = _S["resnet"], band._D
    name, r0, c0, cb = S.use[b]
    r, cs, n = slice(r0, r0 + 128), slice(c0, c0 + cb), S.e15.n_learn
    (Wb, Xd), few, law = band.tile(b, S.use, ROOT / E17_RUN, S.e15, S.e14), slice(n, n + NUMBERS[-1]), None
    ms, rho = np.zeros((len(chips), len(e.t), len(NUMBERS), cb // S.e14.m)), np.zeros((len(chips), 2, len(e.t)))
    for d, c in enumerate(chips):
        chip = Layer(D, MODELS[S.e14.model], (S.e17c.seed_base, 9, 1, c), name)
        A = Own(Wb, Xd, MODELS[S.e14.model], S.e15, S.e14, E9Config(), np.random.SeedSequence([S.e17c.seed_base, 1, 1, b, c]))
        A.take(chip.devices, r, cs, D.q[name][r0 // 128, c0], D.probe[name][r])
        law = law or band.Law(Wb.astype(np.float64), A.p, A.q, _LAW, E2.t, E2.law_draws, S.e14, S.e15, E9Config(), (E2.seed_base, 5, b))
        X = [store_of("resnet", c, ti, b) for ti in range(len(e.t))]
        rho[d] = factors(law, X, True, few)
        for ti, t in enumerate(e.t):
            A.rng = np.random.default_rng(np.random.SeedSequence([S.e17c.seed_base, 2, 1, b, c, S.e17c.t.index(t)]))
            A.given = chip.noise(1 + 2 * ti)[:, r, cs]
            e17.renewal(A, max(t / 2.0, 1.0), X[ti][:n], X[ti][n:], e.corr)
            ms[d, ti] = np.stack([(A.kept[band.OI[P1], :q] ** 2).mean(axis=0) for q in NUMBERS])
    return {"chips": np.array(chips), "ms": ms, "rho": rho}


def law_job(net, b, e):
    """Factors of the law for the arrays with the healthy windows of a tile (chips x 2 x ages)."""
    S = _S[net]
    name, r0, c0, cb = S.use[b]
    few = slice(S.e15.n_learn, S.e15.n_learn + NUMBERS[-1])
    if net == "resnet":
        Wb, Xd = band.tile(b, S.use, ROOT / E17_RUN, S.e15, S.e14)
        A = e17.Array(Wb, Xd, MODELS[S.e14.model], S.e15, S.e14, E9Config(), np.random.SeedSequence([0]))
        law, centre = band.Law(Wb.astype(np.float64), A.p, A.q, _LAW, E2.t, E2.law_draws, S.e14, S.e15, E9Config(), (E2.seed_base, 5, b)), True
    else:
        V, p, q = e18._D.V[name][r0:r0 + 128, c0:c0 + cb], e18._D.probe[name][r0:r0 + 128], float(e18._D.q[name][r0 // 128, c0])
        law, centre = e18.Law(V, p, q, _LAW, C18.t, C18.law_draws, S.e14, S.e15, E9Config(), (C18.seed_base, 5, b)), 0
    return {"rho": np.stack([factors(law, [store_of(net, c, ti, b) for ti in range(len(e.t))], centre, few) for c in S.chips])}


def worker(arg):
    kind, name, *rest, run_dir = arg
    out = run_dir / "records" / f"{name}.npz"
    if out.exists():
        return name, 0.0
    t0 = time.perf_counter()
    rec = {"own": own_job, "law": law_job}[kind](*rest)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return name, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# networks
# ---------------------------------------------------------------------------

class Side(e1411.Net):
    """E14.11's harmful faults of a network with its development windows and the weights of its tiles; the healthy windows of all its tiles."""

    def __init__(self, name, use, dev, cases, e, plan, checks):
        super().__init__(name, use, dev, cases, e)
        self.e17c, self.e15, self.e14 = plan
        self.chips, self.checks = [8 + d for d in range(16)] if name == "resnet" else list(range(C18.chips)), np.array([checks[p] for p in self.parts], float)

    def healthy(self, b):
        """Per centre the healthy windows of a tile over the width of t0 (ages x chips x windows x groups x 2); mean squares per number of test inferences (ages x chips x numbers
        x groups), factor of the law (ages x chips)."""
        m = np.load(ROOT / E1715_RUN / "records" / f"{self.name}_use_{b}.npz")["ms"][:, :, NI]
        if self.name == "vit":
            z = np.load(ROOT / E18_RUN / "records" / f"use_{b}.npz")
            return {o: z["healthy"][e18.CENTRES.index(o)] for o in ("probe", "zero")}, m, z["rho"][e18.CENTRES.index("probe")]
        Z = [np.load(ROOT / r / "records" / f"tile_{b}.npz") for r in (E172_RUN, E176_RUN)]
        return {o: np.concatenate([z["healthy"][i][..., :2] for z in Z], axis=1) for o, i in (("probe", P1), ("zero", 1 - P1))}, m, np.concatenate([z["rho"][P1, 1] for z in Z], axis=1)

    def of_case(self, run_dir, b, c):
        """Mean squares (ages x numbers x groups), factors of the law (2 x ages) and group with the fault, on the tile of the chip."""
        if self.name == "resnet":
            z = e1411._load(run_dir / "records" / f"own_{b}.npz")
            i = z["chips"].tolist().index(c)
            return z["ms"][i], z["rho"][i], int(e1411._load(ROOT / (E148_RUN if c < 16 else E1410_RUN) / "records" / f"own_{c}.npz")[f"group_{b}"])
        z = e1411._load(ROOT / E1715_RUN / "records" / f"vit_use_{b}.npz")
        return z["ms"][:, c][:, NI], e1411._load(run_dir / "records" / f"law_vit_{b}.npz")["rho"][c], int(z["group"][c])


def inverse(width, ms, ms0, rho, qi):
    """Width of t0 with 256 test inferences over the width in use with the number qi. ms, ms0: numbers x groups, rho: factors of the law with all inputs and with few."""
    grow = {"t0": 1.0, "law": rho[0], "law_few": rho[1], "median": np.median(np.sqrt(ms[qi] / ms0[qi]))}[width]
    return band.shrunk(ms0[0]) / (band.shrunk(ms0[qi]) * grow)


def shares(x, L):
    """x: arrays x windows x 2; L: limits per replicate. Per length and replicate the share of the windows, or of the runs of ten, of every array with a sum above its limit."""
    u, back = np.unique(L.astype(np.float32), axis=0, return_inverse=True)
    out = {g: np.empty((len(u), len(x)), np.float32) for g in SPANS}
    for i, (a, b) in enumerate(u):
        h = (x[..., 0] > a) | (x[..., 1] > b)
        for g in SPANS:
            out[g][i] = h.reshape(len(x), -1, g).any(axis=2).mean(axis=1)
    return {g: (v, back.ravel()) for g, v in out.items()}


def level(x, L):
    """Largest of the two sums over its limit, as a factor on the width; beside it a zero, so that it can stand for the two sums."""
    v = np.maximum(x[..., 0] / np.float32(L[0]), np.sqrt(x[..., 1] / np.float32(L[1])))
    return np.stack([v, np.zeros_like(v)], axis=-1)


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables(run_dir, e, tiles, cost, log):
    rows, V = {k: [] for k in ("coverage", "healthy", "widths")}, {}
    put = lambda name, v: dict(zip((name, "lo", "hi"), e17.interval(v[np.isfinite(v)], e.level) if np.isfinite(v).mean() > 0.95 else (float(v[0]), "", "")))  # noqa: E731
    base = ROOT / E1411_RUN
    for net, S in _S.items():
        part = np.array(S.part)
        for b in range(len(part)):                                                                   # a short run takes a part of the tiles
            if b not in tiles[net]:
                S.Wu[:, b] = 0
        S.Wu[S.Wu.sum(axis=1) == 0] = S.Wu[0]
        parts, own = [p for p in S.parts if any(part[b] == p for b in tiles[net])], {p: [b for b in tiles[net] if part[b] == p] for p in S.parts}
        w_part = np.array([S.checks[S.parts.index(p)] for p in parts])
        w_part /= w_part.sum()
        Wp = {p: np.where(S.Wu[:, own[p]].sum(axis=1, keepdims=True) > 0, S.Wu[:, own[p]], 1) for p in parts}
        dev = [np.load(ROOT / E1715_RUN / "records" / f"{net}_dev_{i}.npz")["ms"][0][:, NI] for i in range(len(S.dev))]                                         # chips x numbers x groups
        limits = {}
        for qi, number in enumerate(NUMBERS):                                                        # set again for the number of test inferences, as in E17.15
            for off, centre in (("p1", "probe"), ("none", "zero")):
                if centre == "zero" and qi:
                    continue
                for p in parts:
                    ids = [i for i, q in enumerate(S.dev) if q == p]
                    x = [S.cal[off][i].astype(float) if not qi else scaled(S.cal[off][i].astype(float), np.broadcast_to((band.shrunk(dev[i][:, 0]) / band.shrunk(dev[i][:, qi]))[:, None], S.cal[off][i].shape[:-1])) for i in ids]
                    of, x = np.concatenate([np.full(v[..., 0].size, i) for v, i in zip(x, ids)]), np.concatenate([v.reshape(-1, 2) for v in x])
                    for s, a in SHARES.items():
                        limits[centre, qi, p, s] = np.stack([e17.weighted_quantile(x[:, k], of, S.Wd, 1.0 - a) for k in (0, 1)], axis=1)
        H = {b: S.healthy(b) for b in tiles[net]}
        few = {b: np.load(run_dir / "records" / f"law_{net}_{b}.npz")["rho"] for b in tiles[net]}     # chips x 2 x ages
        w, chip_tile = S.Wu[:, S.tile].astype(float), S.tile
        share = lambda x, m: np.divide((w * x)[:, m].sum(axis=1), w[:, m].sum(axis=1), out=np.full(len(w), np.nan), where=w[:, m].sum(axis=1) > 0)  # noqa: E731,B023
        C = [S.of_case(run_dir, b, c) for b, c, _ in S.cases]
        for ti, t in enumerate(e.t):
            lost = cost[net].get(t)
            sets = {"at 1e4 t0": np.ones(len(C), bool), **({"at this age": lost > HARM * e.n_further} if lost is not None else {})}
            raw = {o: S.windows(base, ti, off, "t0") for o, off in (("probe", "p1"), ("zero", "none"))}
            rho = {b: np.concatenate([H[b][2][ti][:, None], few[b][:, 1, ti][:, None]], axis=1) for b in tiles[net]}
            grown = {k: np.concatenate(v) for k, v in {"law": [rho[b][:, 0] for b in tiles[net]], "law_few": [rho[b][:, 1] for b in tiles[net]],
                                                       **{f"median_{n}": [np.median(np.sqrt(H[b][1][ti][:, q] / H[b][1][0][:, q]), axis=1) for b in tiles[net]] for q, n in enumerate(NUMBERS)}}.items()}
            for name, v in grown.items():
                rows["widths"].append({"network": net, "t_rel": t, "width": name, "arrays": len(v), "over_t0": float(v.mean()), "lowest": float(v.min()), "highest": float(v.max()), "difference_to_law": float(np.sqrt(((v / grown["law"] - 1) ** 2).mean()))})
            for rule, centre, width, numbers in RULES:
                for number in numbers:
                    qi = NUMBERS.index(number)
                    if centre == "zero":
                        h, f = {b: H[b][0]["zero"][ti] for b in tiles[net]}, raw["zero"]
                    else:
                        h = {b: scaled(H[b][0]["probe"][ti], np.broadcast_to(np.stack([inverse(width, H[b][1][ti][d], H[b][1][0][d], rho[b][d], qi) for d in range(len(S.chips))])[:, None], H[b][0]["probe"][ti].shape[:-1])) for b in tiles[net]}
                        g = np.array([inverse(width, ms[ti], ms[0], rh[:, ti], qi)[k] for ms, rh, k in C])
                        f = scaled(raw["probe"], np.broadcast_to(g[:, None], raw["probe"].shape[:-1]))
                    h = {b: v.transpose(0, 2, 1, 3).reshape(-1, v.shape[1], 2) for b, v in h.items()}    # arrays and groups x windows x 2
                    how = {s: (h, f, {p: limits[centre, qi, p, s] for p in parts}) for s in SHARES}
                    if rule == EQUAL[0]:                                                             # one factor per part on the limits of the sample, set again in every replicate
                        lh, lf, lim = {}, np.empty_like(f), {}
                        for p in parts:
                            L = limits[centre, qi, p, EQUAL[2]][0]
                            lh.update({b: level(h[b], L) for b in own[p]})
                            on = part[chip_tile] == p
                            lf[on] = level(f[on], L)
                            v, of, alpha = np.concatenate([lh[b][..., 0].ravel() for b in own[p]]), np.concatenate([np.full(lh[b][..., 0].size, b) for b in own[p]]), V[net, EQUAL[1], number, EQUAL[2], ti, p]
                            o, W = np.argsort(v, kind="stable"), np.zeros((len(alpha), len(part)), int)
                            v, of, fac = v[o], of[o], np.empty(len(alpha))
                            W[:, own[p]] = Wp[p]
                            for r, a in enumerate(alpha):                                            # the largest share that is not above that of the law
                                c = np.cumsum(W[r][of])
                                fac[r] = v[min(np.searchsorted(c, (1.0 - a) * c[-1] - 1e-3, side="left"), len(v) - 1)]
                            lim[p] = np.stack([fac, np.full(len(fac), np.inf)], axis=1)
                        how["equal"] = lh, lf, lim
                    for s, (x, y, lim) in how.items():
                        rate = {}
                        for p in parts:
                            got = [shares(x[b], lim[p]) for b in own[p]]
                            for span in SPANS:
                                v = np.stack([z[span][0].mean(axis=1)[z[span][1]] for z in got], axis=1)
                                rate[span, p] = (v * Wp[p]).sum(axis=1) / Wp[p].sum(axis=1)
                                if span == 1:
                                    V[net, rule, number, s, ti, p] = rate[span, p]
                        key = {"network": net, "rule": rule, "test_inferences": number, "limits": s, "t_rel": t}
                        D = {span: np.empty((len(w), len(y)), np.float32) for span in SPANS}
                        for p in parts:
                            on = np.nonzero(part[chip_tile] == p)[0]
                            if on.size:
                                for span, (v, back) in shares(y[on], lim[p]).items():
                                    D[span][:, on] = v[back]
                        for span in SPANS:
                            V[net, rule, number, s, ti, "network", span] = q = np.stack([rate[span, p] for p in parts], axis=1) @ w_part
                            for p, v in [*((p, rate[span, p]) for p in parts), ("network", q)]:
                                rows["healthy"].append({**key, "inferences": 100 * span, "part": p, **put("reported", v)})
                            for which, m in sets.items():
                                V[net, rule, number, s, ti, which, span], d = share(D[span], m), D[span][0][m]
                                rows["coverage"].append({**key, "inferences": 100 * span, "harmful": which, "cases": int(m.sum()), **put("reported", V[net, rule, number, s, ti, which, span]), "every_time": int((d == 1).sum()), "less_than_half": int((d < 0.5).sum()),
                                                         "loss_reported": float((d * lost[m]).sum() / lost[m].sum()) if lost is not None and lost[m].sum() else ""})
                            S.seen[rule, number, s, span, t] = D[span][0]
            log.info("tables: %s, %g t0", net, t)
    tp, at = e.t.index(e.t_primary), "at 1e4 t0"
    title = {"resnet": "ResNet-18", "vit": "transformer"}
    claims = [(f"{title[n]}: law, limits quarter, runs of 1000 inferences, {NUMBERS[1]} test inferences minus {NUMBERS[0]}", V[n, "law", NUMBERS[1], "quarter", tp, at, 10] - V[n, "law", NUMBERS[0], "quarter", tp, at, 10]) for n in _S]
    claims += [(f"{title[n]}: windows of 100, law with limits quarter minus the fixed width at the same share of healthy windows", V[n, "law", NUMBERS[0], "quarter", tp, at, 1] - V[n, "fixed", NUMBERS[0], "equal", tp, at, 1]) for n in _S]
    claims += [(f"{title[n]}: windows of 100, limits quarter, law minus the fixed width", V[n, "law", NUMBERS[0], "quarter", tp, at, 1] - V[n, "fixed", NUMBERS[0], "quarter", tp, at, 1]) for n in _S]
    rows["primary"] = claims_table([(what, v[np.isfinite(v)]) for what, v in claims], e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def compare(run_dir, rows, e, tiles, log, whole):
    """R0: against the records and the tables of the earlier runs."""
    d = [0.0, 0.0, 0.0]
    for b in sorted({b for b, _, _ in _S["resnet"].cases}):
        z = np.load(run_dir / "records" / f"own_{b}.npz")
        for i, c in enumerate(z["chips"]):
            for ti in range(len(e.t)):
                old = e1411._load(ROOT / (E148_RUN if c < 16 else E1410_RUN) / "records" / f"own_{c}.npz" if ti == 2 else ROOT / E1411_RUN / "records" / f"own_resnet_{ti}_{c}_0.npz")
                d = [max(d[0], np.abs(z["ms"][i, ti, 0] / old[f"ms_{b}"][1, 1] - 1).max(), np.abs(z["ms"][i, 0, 0] / old[f"ms_{b}"][1, 0] - 1).max()), max(d[1], abs(z["rho"][i, 0, ti] / old[f"rho_{b}"][1] - 1)), d[2]]
    for net, S in _S.items():
        for b in tiles[net]:
            d[2] = max(d[2], np.abs(np.load(run_dir / "records" / f"law_{net}_{b}.npz")["rho"][:, 0].T / S.healthy(b)[2] - 1).max())
    log.info("R0: largest relative difference from the earlier runs: mean squares of 256 test inferences on the own tiles %.1e, factor of the law there %.1e, on the arrays with the healthy windows %.1e", *d)
    was = {(r["network"], int(r["tile"]), int(r["chip"]), r["fault"]): r for r in read(ROOT / E1410_RUN / "cases.csv")}
    v = [np.abs(S.seen[rule, 256, s, g, e.t_primary] - [float(was[net, b, c, COLUMN[f]][f"{rule}_{s}_{100 * g}"]) for b, c, f in S.cases]).max() for net, S in _S.items() for rule in ("constant", "law", "median") for s in SHARES for g in SPANS]
    log.info("R0: reports of the single faults at 10^4 t0 against cases.csv of E14.10, largest difference %.1e", max(v))
    was = {(r["network"], float(r["t_rel"]), int(r["tile"]), int(r["chip"]), r["fault"]): float(r["reported"]) for r in read(ROOT / E1411_RUN / "cases.csv")}
    v = [np.abs(S.seen["law", 256, "quarter", 10, t] - [was[net, t, b, c, COLUMN[f]] for b, c, f in S.cases]).max() for net, S in _S.items() for t in e.t]
    log.info("R0: runs of 1000 inferences with a report at every age (law, quarter) against cases.csv of E14.11, largest difference %.1e", max(v))
    if not whole:                                                                                    # the tables hold all tiles
        return
    old = {(r["network"], r["rule"], r["limits"], int(r["inferences"]), float(r["t_rel"]), r["harmful"]): float(r["reported"]) for r in read(ROOT / E1411_RUN / "coverage.csv")}
    v = [abs(r["reported"] - old[k]) for r in rows["coverage"] if r["test_inferences"] == 256 and (k := (r["network"], r["rule"], r["limits"], r["inferences"], r["t_rel"], r["harmful"])) in old]
    log.info("R0: %d of %d shares of coverage.csv of E14.11, largest difference %.1e", len(v), len(old), max(v))
    old = {(r["network"], r["width"], int(r["inferences"]), r["limits"], float(r["t_rel"]), r["part"]): float(r["windows_reported"]) for r in read(ROOT / E1715_RUN / "rates.csv") if r["fault_present"] == "after"}
    v = [abs(r["reported"] - old[k]) for r in rows["healthy"] if r["inferences"] == 100 and (k := (r["network"], r["rule"], r["test_inferences"], r["limits"], r["t_rel"], r["part"])) in old]
    log.info("R0: %d shares of healthy windows with 256 and 32 test inferences against rates.csv of E17.15, largest difference %.1e", len(v), max(v))


def main() -> int:
    global _LAW
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/E14.13")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = dataclasses.replace(E1413Config(), workers=args.workers, n_boot=100 if args.smoke else 1000)
    runs = {k: ROOT / v for k, v in (("E14.10", E1410_RUN), ("E14.11", E1411_RUN), ("E14.8", E148_RUN), ("E17.15", E1715_RUN), ("E17", E17_RUN), ("E17.2", E172_RUN), ("E17.6", E176_RUN), ("E18", E18_RUN))}
    plan3 = plan17(runs["E17"])
    own = ("E14.13/E14_13_few_and_fixed.py", "E14.13/E14_13_config.py", "E14.13/E14_13_protocol.md", "E14.13/independent/e1413_check.py", "E14.11/E14_11_other_ages.py", "E14.11/E14_11_config.py", "E14.8/E14_8_same_devices.py", "E14.8/E14_8_config.py", "E17.2/E17_2_band_width.py",
           "E17.2/E17_2_config.py", "E17.10/E17_10_renewal_interval.py", "E17.15/E17_15_config.py", "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E14.4/E14_4_costly_faults.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs.values()] + [runs["E14.10"] / "cases.csv", runs["E14.11"] / "cases.csv", runs["E14.11"] / "coverage.csv", runs["E17.15"] / "rates.csv", runs["E17"] / "partial" / "blocks.json", runs["E17"] / "partial" / "design.npz"]
                           + [p for k, g in (("E14.10", "own_*"), ("E14.11", "own_*"), ("E14.8", "own_*"), ("E17.15", "*_use_*"), ("E17.15", "*_dev_*"), ("E17.2", "tile_*"), ("E17.6", "tile_*"), ("E17", "cal_*"), ("E18", "*")) for p in sorted((runs[k] / "records").glob(f"{g}.npz"))]
                           + [p for k, g in (("E17.2", "chip_*"), ("E17.6", "chip_*"), ("E18", "use_*")) for p in sorted((runs[k] / "partial").glob(f"{g}.npz"))] + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    missing = [k for k, v in h0.items() if v is None]
    if missing and not args.smoke:
        print("E14.13: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_13": {k: v for k, v in dataclasses.asdict(e).items() if k != "workers"}, "runs": {k: v.name for k, v in runs.items()}, "numbers": NUMBERS, "rules": RULES, "shares": SHARES, "equal": EQUAL, "spans": SPANS, "harm": HARM, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(NUMBERS)} numbers of test inferences, {len(e.t)} ages, both networks")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    e17c, e15, e14 = plan3
    e18._LIB = e18.compiled()
    band._D, e18._D = e17.Design(e17c, e14, e15), e18.Design(C18, e14, e15)
    D18, (dev18, use18) = e18._D, e18._D.tiles()
    use, dev = {"resnet": [tuple(b) for b in J["blocks"]["use"]], "vit": use18}, {"resnet": [tuple(b) for b in J["blocks"]["dev"]], "vit": dev18}
    checks = {"resnet": J["checks"], "vit": {k: sum(math.ceil(D18.M0[n].shape[0] / 128) * math.ceil(D18.M0[n].shape[1] / e14.m) * D18.hw[n][0] for n in D18.M0 if n.startswith("blocks") and e18.kind_of(n) == k) for k in KINDS}}
    tiles, cost, table = {n: [b for b in range(len(use[n])) if not args.smoke or b % 4 == 0] for n in NETS}, {}, read(runs["E14.11"] / "cases.csv")
    for n in NETS:                                                                                   # the faults of E14.11 and the images that they cost
        lost = {}
        for r in table:
            if r["network"] == n and int(r["tile"]) in tiles[n]:
                lost.setdefault(float(r["t_rel"]), {})[int(r["tile"]), int(r["chip"]), COLUMN.index(r["fault"])] = r["lost"]
        cases = sorted(lost[e.t_primary])
        cost[n] = {t: np.array([int(v[c]) for c in cases]) for t, v in lost.items() if "" not in v.values()}
        _S[n] = Side(n, use[n], dev[n], cases, e, plan3, checks[n])
        _S[n].seen = {}
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(E2.t))
    _LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    log.info("ready: %s (%.0f s)", ", ".join(f"{len(S.cases)} harmful faults in {len(set(S.tile))} tiles of the {n}, healthy windows of {len(tiles[n])} tiles" for n, S in _S.items()), time.perf_counter() - t0)
    R = _S["resnet"]
    jobs = [("own", f"own_{b}", b, sorted({c for q, c, _ in R.cases if q == b}), e, run_dir) for b in sorted(set(R.tile.tolist()))]
    pooled(jobs + [("law", f"law_{n}_{b}", n, b, e, run_dir) for n in NETS for b in tiles[n]], e, log, t0, worker)
    a, b = own_job(*jobs[0][2:-1]), np.load(run_dir / "records" / f"{jobs[0][1]}.npz")
    log.info("R2: one tile computed again, every record equal: %s", all(np.array_equal(a[k], b[k]) for k in b))
    rows = tables(run_dir, e, tiles, cost, log)
    compare(run_dir, rows, e, tiles, log, not args.smoke)
    for name, x in rows.items():
        for r in x:
            if name in ("primary", "widths") or (r["limits"] != "full" and r["t_rel"] == e.t_primary and r.get("part", "network") == "network" and r.get("harmful", "at 1e4 t0") == "at 1e4 t0"):
                log.info("%s: %s", name, ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
