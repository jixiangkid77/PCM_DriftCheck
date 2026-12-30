#!/usr/bin/env python3
"""E12.10: inferences and verifications until a fault is found with the width of the law, with the width kept from t0, and with test reads, both networks.

Run from the project root:

    python experiments/E12.10/E12_10_fixed_width.py              (full run)
    python experiments/E12.10/E12_10_fixed_width.py --smoke      (pipeline check: one tile per stage on chips 0 to 8, every tenth tile of the transformer on two chips, two ages)
    python experiments/E12.10/E12_10_fixed_width.py --resume results/E12.10/<runstamp>

Needs the runs named in the configuration, and data/E14 and data/E18. Outputs per run: results/E12.10/<runstamp>/{config.json, limits.csv, found.csv, times.csv,
cost.csv, bursts.csv, differences.csv, primary.csv, records/*.npz}, logs/E12.10/E12.10_<runstamp>.log.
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
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
import E12_2_policies as e122  # noqa: E402
from E12_3_config import E123Config  # noqa: E402
import E12_3_confirmation as e123  # noqa: E402
from E12_4_config import REFERENCES, E124Config  # noqa: E402
import E12_4_continuous as e124  # noqa: E402
from E12_5_config import E125Config  # noqa: E402
from E12_6_config import E126Config  # noqa: E402
import E12_6_schedule as e126  # noqa: E402
from E12_7_config import BURSTS as BURSTS_7, FAULTS as FAULTS_7  # noqa: E402
import E12_7_law_width as e127  # noqa: E402
import E12_9_more_arrays as e129  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_9_more_arrays as e179  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_4_renewal_interval as e184  # noqa: E402
from E18_6_config import FAULTS as FAULTS_18, POLICIES as POLICIES_18, E186Config  # noqa: E402
import E18_6_time_to_find as e186  # noqa: E402
from E12_10_config import AGAINST, BURST_FAULTS, BURSTS, COSTLY, E127_RUN, E129_RUN, E176_RUN, E186_RUN, E18_RUN, MAIN, POLICIES, E1210Config  # noqa: E402

EXP, C18, T_TEST, NETS = "E12.10", E18Config(), e127.T_TEST, ("resnet", "vit")
FAULTS, OP = {"resnet": FAULTS_7, "vit": FAULTS_18}, e186.CENTRE["probe"]
READS = {p: v for p, (w, v) in POLICIES.items() if w == "reads"}
KEYS = ("reports", "first", "caught", "verified", "burst")
_S = {}


def top(x, a):
    return float(np.quantile(x, 1.0 - a, method="inverted_cdf"))


def flags_of(far, off, n):
    """Reports of the reads 0 to n - 1, which take the probe, the first and the second reference in turn (reads x groups); far and off: one row per read or one for all."""
    i = np.arange(n)
    return np.stack([np.broadcast_to(x, (n, x.shape[-1])) for x in (far, *off)])[i % 3, i]


# ---------------------------------------------------------------------------
# one array of either network
# ---------------------------------------------------------------------------

class Resnet:
    """A tile of the ResNet-18 on a chip, with the draws of E12.9."""

    def __init__(self, bi, c):
        S, e3 = _S["resnet"], E123Config()
        self.S, self.bi, self.c = S, bi, c
        self.A = A = e124.array(S["use"][bi], bi, c, 1, S["e17c"], S["e15"], S["e14"], S["view"])
        A.__class__ = e126.Array
        self.N, self.K, self.g, self.s0, self.part = S["N"], A.K, A.fp["g"], None, S["part"][bi]
        r = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 4, bi, c]))
        r.integers(0, e3.period_check, A.K), r.integers(0, e3.period_probe), [r.integers(0, x) for x in e3.bit_windows]
        self.onset = int(r.integers(0, 1000))
        r = np.random.default_rng(np.random.SeedSequence([E125Config().seed_base, 4, bi, c]))
        self.starts = np.stack([r.integers(0, 1000 - n + 1, 8) for n in BURSTS_7]) + 1000 * np.arange(8)
        self.at = np.arange(int(np.random.default_rng(np.random.SeedSequence([E126Config().seed_base, 5, bi, c, T_TEST])).integers(T_TEST // 3)), self.N, T_TEST // 3)

    def age(self, t):
        S, e3, A = self.S, E123Config(), self.A
        i = S["e17c"].t.index(t)
        A.rng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 3, self.bi, self.c, e3.t.index(t) if t in e3.t else len(e3.t)]))
        self.k = A.renewed(max(t / 2.0, 1.0), *e123.codes(S["view"], "use", self.c, self.bi, "store", i, S["e15"].n_learn))
        self.X, self.R, self.t = e123.codes(S["view"], "use", self.c, self.bi, "use", i), A.read(t), t
        self.s0 = e123.spread_of(self.k, "p1") if self.s0 is None else self.s0
        self.width, self.e = {"law": self.s0 * e127.law_factor(S["law"], self.bi, self.c, t), "t0": self.s0}, self.k["e"]

    def cols(self, g):
        return e122.cols(self.A, g)

    def view(self, f=None):
        """Statistic over either width, squared errors of the columns and reports of the test reads; with a fault those of its group."""
        A, k, n = self.A, self.k, len(self.at)
        A.fault = f
        cs, s, cd, ck, _ = A.healthy(self.X, self.R, False)
        u, E2 = A.statistics(self.X, cs, s, k, slice(None))[e129.P1], A.errors(self.X, cd, ck, k["kappa"]) ** 2
        far, off = e126.test_reads(A, self.R, k, np.zeros((n, 3, A.C + A.K)))
        A.fault = None
        on = slice(None) if f is None else slice(self.g, self.g + 1)
        return {n_: (u / w)[:, on] for n_, w in self.width.items()}, E2 if f is None else E2[:, self.cols(self.g)], {p: flags_of(far > self.S["move"][self.part, self.t, p], off, n)[:, on] for p in READS}


class Tile(e186.Tile):
    """E18.6's tile with the codes of its data columns for the probe input."""

    def codes(self, S):
        return self.A.healthy(self.A.p[None], S, False)[2:4]

    def renew(self, ti, t):
        A, kept, read = self.A, [], self.A.read
        A.read = lambda age: kept.append(read(age)) or kept[-1]
        k = super().renew(ti, t)
        del A.read                                                            # the method of the class again
        k["y"] = self.codes(kept[0])[0][0].astype(float)
        return k

    def moved(self, cd, k):
        """Largest change of a probe code of every group since the renewal, after one common factor, over the mean magnitude of the codes (E12.6)."""
        y, y0 = cd[0].astype(float), k["y"]
        dy = np.abs(y - float(y @ y0) / max(float(y0 @ y0), 1e-12) * y0) / max(float(np.abs(y0).mean()), 1e-12)
        return dy.reshape(self.A.K, self.A.m).max(axis=1)


class Vit:
    """A tile of the transformer on a chip, with the draws of E18.6."""

    def __init__(self, bi, c):
        S, s6 = _S["vit"], E186Config().seed_base
        self.S, self.T, self.s0, self.N, self.part = S, Tile(1, bi, S["use"][bi], c, S["e15"], S["e14"]), None, S["N"], S["part"][bi]
        self.K, self.g, self.rho = self.T.A.K, self.T.fp["g"], np.load(ROOT / E18_RUN / "records" / f"use_{bi}.npz")["rho"][OP, :, c]
        self.onset = int(np.random.default_rng(np.random.SeedSequence([s6, 4, bi, c])).integers(0, 1000))
        r = np.random.default_rng(np.random.SeedSequence([s6, 5, bi, c]))
        self.starts = np.stack([r.integers(0, 1000 - n + 1, 8) for n in BURSTS]) + 1000 * np.arange(8)
        self.at = np.arange(int(np.random.default_rng(np.random.SeedSequence([S["e"].seed_base, 5, bi, c])).integers(T_TEST // 3)), self.N, T_TEST // 3)

    def age(self, t):
        T, i = self.T, C18.t.index(t)
        self.k = T.renew(i, t)
        self.X, self.R, self.cd, self.ck = T.use(i, t)
        self.s0, self.t = band.shrunk(self.k["all"][OP]) if self.s0 is None else self.s0, t
        self.width, self.e = {"law": self.s0 * float(self.rho[i]), "t0": self.s0}, self.k["e"]
        self.probe = T.codes(self.R)

    def cols(self, g):
        return np.r_[g * self.T.A.m:(g + 1) * self.T.A.m, self.T.A.C + g]

    def view(self, f=None):
        T, A, k, g, n = self.T, self.T.A, self.k, self.g, len(self.at)
        code, ref = self.probe[0].copy(), np.array(REFERENCES)
        off = np.zeros((2, 1, self.K), bool)
        if f is None:
            on, u, E2 = slice(None), T.residual(self.X, self.cd, self.ck, k["P"])["probe"], T.errors(self.X, self.cd, self.ck) ** 2
        else:
            on, (cg, kg) = slice(g, g + 1), T.group(self.X, self.R, f, self.cd, self.ck)
            u = T.residual(self.X, cg, kg, k["P"][on])["probe"]
            E2 = (T.kappa * np.concatenate([cg * A.q, kg * (A.q * A.stp)], axis=1) - self.X @ T.W[:, self.cols(g)]) ** 2
            code[:, g * A.m:(g + 1) * A.m] = T.group(A.p[None], self.R, f, *self.probe)[0]
            if f.startswith(("adc_", "flip_")):                               # the references do not pass the array
                off[:, 0, g] = np.abs(e126.corrupt(ref, f) - ref) > E124Config().reference_steps
        far = T.moved(code, k)[None]
        return {n_: u / w[on] for n_, w in self.width.items()}, E2, {p: flags_of(far > self.S["move"][self.part, self.t, p], off, n)[:, on] for p in READS}


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def dev_states(S, bi):
    """Read states of the development arrays of a tile of the transformer after a renewal at half the age, with the inputs stored at t0 at every age, as in
    E12.4: age, chip, state, tile, what the renewal keeps, read state."""
    e, D, b = S["e"], S["D"], S["dev"][bi]
    for c in range(e.dev_chips):
        T = Tile(0, bi, b, c, S["e15"], S["e14"])
        first = T.P[f"store_0_{bi}"]
        for ti, t in enumerate(S["ages"]):
            i, gain = C18.t.index(t), np.ones(len(D.V))
            T.chip.at(max(t / 2.0, 1.0), 1 + 2 * i)
            gain[list(D.V).index(b[0])] = T.chip.gains("probe")[b[0]]
            T.P = {f"gain_{i}": gain, f"store_{i}_{bi}": first}
            k = T.renew(i, t)
            for q in range(e.dev_states):
                T.A.state(100 + 4 * i + q)
                yield ti, c, q, T, k, T.A.read(t)


def dev_job(bi):
    """Transformer, development arrays: change of the probe codes since the renewal (ages x chips x states x groups)."""
    S = _S["vit"]
    far = np.zeros((len(S["ages"]), S["e"].dev_chips, S["e"].dev_states, S["dev"][bi][3] // S["e14"].m))
    for ti, c, q, T, k, R in dev_states(S, bi):
        far[ti, c, q] = T.moved(T.codes(R)[0], k)
    return {"far": far}


def window_job(bi):
    """ResNet-18, healthy groups: per window the level at which it reaches one of the limits of quarter with the width of t0, and whether quarter reports it."""
    S = _S["resnet"]
    e, w, L = S["e"], S["e15"].window, S["quarter"][S["part"][bi]]
    out = {k: np.zeros((len(e.t), e.chips_resnet, S["N"] // w, S["use"][bi][3] // S["e14"].m), v) for k, v in (("level", np.float64), ("reported", bool))}
    for c in range(e.chips_resnet):
        O = Resnet(bi, c)
        for ti, t in enumerate(e.t):
            O.age(t)
            A = O.A
            cs, s, *_ = A.healthy(O.X, O.R, False)
            u = A.statistics(O.X, cs, s, O.k, slice(None))[e129.P1]
            a, b = e17.three(u / O.width["t0"], w), e17.three(u / O.width["law"], w)
            out["level"][ti, c], out["reported"][ti, c] = level(a, L), (b[..., 0] > L[0]) | (b[..., 1] > L[1])
    return out


def level(x, L):
    """Factor on both limits at which a window is reported (the second one takes its square)."""
    return np.maximum(x[..., 0] / L[0], np.sqrt(x[..., 1] / L[1]))


def outcomes(O, z, E2, flags, g):
    """Per policy the inferences at which group g is reported and whether the verification fails."""
    S, ch, out = O.S, e124.Checks(E2, O.e[O.cols(g)]), []
    w, L, f = S["e15"].window, S["quarter"][O.part], S["factor"][O.part, O.t]
    for p, (width, equal) in POLICIES.items():
        if width == "reads":
            a = O.at[flags[p]]
        else:
            q = f if equal else 1.0
            a = e122.first_reports(z[width][:, None], (L[0] * q, L[1] * q * q), w)
            a = a[a >= 0]
        out.append((a, ch.fail(a, S["e"].n_verify, S["tol"][O.part]) if len(a) else np.zeros(0, bool)))
    return out


def tile_job(net, bi):
    """Reports and failed verifications of the healthy groups; per fault the inferences from its onset to the first report and to the end of the first
    verification that fails, and the verifications up to then; per error that ends whether a report while it lasted led to a verification that fails."""
    S, faults = _S[net], FAULTS[net]
    e, chips = S["e"], S["chips"]
    nT, nP, K, last = len(e.t), len(POLICIES), S["use"][bi][3] // S["e14"].m, e.horizon[-1]
    rec = {k: np.zeros((nT, chips, nP, K), np.int32) for k in ("reports", "failed")}
    rec.update({k: np.full((nT, chips, len(faults), nP), v, np.int32) for k, v in (("first", -1), ("caught", -1), ("verified", 0))})
    rec["burst"] = np.zeros((nT, chips, len(BURST_FAULTS), len(BURSTS), 8, nP), bool)
    for c in range(chips):
        O = {"resnet": Resnet, "vit": Vit}[net](bi, c)
        g, cols, N = O.g, O.cols(O.g), O.N
        for ti, t in enumerate(e.t):
            O.age(t)
            z, E2, fl = O.view()
            for gg in range(K):
                for p, (a, y) in enumerate(outcomes(O, {k: v[:, gg] for k, v in z.items()}, E2[:, O.cols(gg)], {k: v[:, gg] for k, v in fl.items()}, gg)):
                    rec["reports"][ti, c, p, gg], rec["failed"][ti, c, p, gg] = len(a), y.sum()
            for f in faults + BURST_FAULTS:
                zf, Ef, ff = O.view(f)

                def follow(on):
                    return outcomes(O, {k: np.where(on, zf[k][:, 0], z[k][:, g]) for k in zf}, np.where(on[:, None], Ef, E2[:, cols]), {k: np.where(on[O.at], ff[k][:, 0], fl[k][:, g]) for k in ff}, g)  # noqa: B023
                if f in BURST_FAULTS:
                    for li, n in enumerate(BURSTS):
                        on, at = np.zeros(N, bool), O.starts[li]
                        for a0 in at:
                            on[a0:a0 + n] = True
                        for p, (a, y) in enumerate(follow(on)):
                            rec["burst"][ti, c, BURST_FAULTS.index(f), li, :, p] = [((a[y] >= a0) & (a[y] < a0 + n)).any() for a0 in at]
                    continue
                at = ti, c, faults.index(f)
                for p, (a, y) in enumerate(follow(np.arange(N) >= O.onset)):
                    y, a = y[a >= O.onset], a[a >= O.onset] - O.onset
                    end = a + e.n_verify
                    if len(a):
                        rec["first"][(*at, p)] = a.min()
                    if y.any():
                        rec["caught"][(*at, p)] = end[y][0]
                    rec["verified"][(*at, p)] = int(np.nonzero(y)[0][0]) + 1 if y.any() and end[y][0] <= last else (end <= last).sum()
    return rec


def worker(arg):
    kind, i, run_dir = arg
    out = run_dir / "records" / f"{kind}_{i}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = dev_job(i) if kind == "dev" else window_job(i) if kind == "windows" else tile_job(kind, i)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# limits
# ---------------------------------------------------------------------------

def move_limits(S, stage, records):
    """(part, age, policy) -> limit of the change of a probe code: the share of the healthy groups above it is that of E12.6, or a quarter of it."""
    out, a = {}, E126Config().alpha_window * T_TEST / S["e15"].window
    for s in dict.fromkeys(stage):
        M = np.concatenate([records[b].reshape(len(records[b]), -1) for b in np.nonzero(stage == s)[0]], axis=1)
        out.update({(s, t, p): top(M[S["ages"].index(t)], a * q) for t in S["e"].t for p, q in READS.items()})
    return out


def equal_factors(S, L, R):
    """(part, age) -> factor on both limits with which the width of t0 reports as many healthy windows as quarter, halfway between two windows."""
    out, count = {}, {}
    for s in dict.fromkeys(S["part"][b] for b in L):
        ids = [b for b in L if S["part"][b] == s]
        for ti, t in enumerate(S["e"].t):
            v, k = np.sort(np.concatenate([L[b][ti].ravel() for b in ids]).astype(np.float64))[::-1], int(sum(R[b][ti].sum() for b in ids))
            out[s, t], count[s, t] = 0.5 * (v[k - 1] + v[k]) if k else 1.001 * v[0], (k, v.size)
    return out, count


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def tables(run_dir, nets):
    rows, V = {k: [] for k in ("found", "times", "cost", "bursts", "differences")}, {}
    for net in nets:
        S, faults = _S[net], FAULTS[net]
        e, ids = S["e"], S["ids"]
        su = np.array([S["part"][b] for b in ids])
        parts, W, tw = [p for p in S["weight"] if p in set(su)], e17.resamples(su, e.n_boot, S["replicates"]), S["tile_w"][ids]
        sw, w = np.array([S["weight"][p] for p in parts], float), W * tw
        sw, Z = sw / sw.sum(), [np.load(run_dir / "records" / f"{net}_{b}.npz") for b in ids]
        put = lambda name, v: dict(zip((name, f"{name}_lo", f"{name}_hi"), e17.interval(v, e.level)))  # noqa: E731,B023
        over = lambda x: (w * x).sum(axis=1) / w.sum(axis=1)  # noqa: E731,B023   x: per tile
        sets = {**{f: [faults.index(f)] for f in faults}, "costly": [faults.index(f) for f in COSTLY[net]], "nine": [faults.index(f) for f in e17.HARM]}
        for ti, t in enumerate(e.t):
            for p, name in enumerate(POLICIES):
                key, cost = {"network": net, "policy": name, "t_rel": t}, {}
                for col, k in (("verifications", "reports"), ("failed", "failed")):
                    x = np.array([z[k][ti, :, p].mean() for z in Z]) * 1000.0 / S["N"]          # per group and 1000 inferences
                    st = np.stack([(W * x)[:, su == k_].sum(axis=1) / W[:, su == k_].sum(axis=1) for k_ in parts], axis=1)
                    cost[col] = {"network": st @ sw, **{k_: st[:, i] for i, k_ in enumerate(parts)}}
                V[net, name, t, "verifications"] = cost["verifications"]["network"]
                rows["cost"] += [{**key, "part": q, **put("verifications", cost["verifications"][q]), **put("failed", cost["failed"][q])} for q in ["network"] + parts]
                for f, ix in sets.items():
                    c = np.stack([z["caught"][ti][:, ix, p] for z in Z])                        # tiles x chips x faults
                    for h in e.horizon:
                        V[net, name, t, f, h] = over(((c >= 0) & (c <= h)).mean(axis=(1, 2)))
                        rows["found"].append({**key, "fault": f, "within": h, **put("caught", V[net, name, t, f, h])})
                    if len(ix) == 1:
                        x, own, r = np.where((c < 0) | (c > e.horizon[-1]), 10 ** 6, c)[..., 0], np.repeat(np.arange(len(ids)), c.shape[1]), {**key, "fault": f}
                        for q in e.quantiles:
                            v = e17.weighted_quantile(x.ravel(), own, w, q)
                            r.update({f"q{q:g}{s}": int(a) if a <= e.horizon[-1] else -1 for s, a in zip(("", "_lo", "_hi"), (v[0], *np.quantile(v[1:], [(1 - e.level) / 2, (1 + e.level) / 2], method="nearest")))})
                        ok, n = x <= e.horizon[-1], np.stack([z["verified"][ti][:, ix[0], p] for z in Z])
                        rows["times"].append({**r, "verifications_up_to_the_catch": float((tw[:, None] * n * ok).sum() / (tw[:, None] * ok).sum()) if ok.any() else ""})
                for fi, f in enumerate(BURST_FAULTS):
                    for li, n in enumerate(BURSTS):
                        rows["bursts"].append({**key, "error": f, "inferences": n, **put("caught", over(np.array([z["burst"][ti, :, fi, li, :, p].mean() for z in Z])))})
            for name in AGAINST:
                D = {q: V[(net, MAIN, t, *q)] - V[(net, name, t, *q)] for q in (("costly", 100), ("costly", 1000), ("nine", 1000), ("verifications",))}
                rows["differences"] += [{"network": net, "t_rel": t, "minus": name, "quantity": q[0], "within": q[1] if len(q) > 1 else "", **put("difference", v)} for q, v in D.items()]
                V.update({(net, name, t, "minus", *q): v for q, v in D.items()})
    e, claims = _S[nets[0]]["e"], []
    for what, q, name in (("costly found within 1000 inferences", ("costly", 1000), "fixed_equal"), ("costly found within 100 inferences", ("costly", 100), "tests_quarter"), ("nine faults found within 1000 inferences", ("nine", 1000), "fixed_equal"),
                          ("costly found within 1000 inferences", ("costly", 1000), "fixed_quarter")):
        claims += [(f"{net}: {what}, {MAIN} minus {name}", V[(net, name, e.t_primary, "minus", *q)]) for net in nets]
    rows["primary"] = e1710.claims_table(claims, e)
    for k, v in rows.items():
        net14.write_csv(run_dir / f"{k}.csv", v)
    return rows


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E12.10")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = dataclasses.replace(E1210Config(), **({"t": (1.0, 1e4), "chips_resnet": 9, "chips_vit": 2, "dev_chips": 2, "n_boot": 200, "workers": 1} if args.smoke else {}))
    old7, old9, run18, old6 = (ROOT / r for r in (E127_RUN, E129_RUN, E18_RUN, E186_RUN))
    p7 = json.loads((old7 / "config.json").read_text(encoding="utf-8"))["plan"]
    runs = {k: ROOT / "results" / k / p7[n] for k, n in (("E17", "e17_run"), ("E17.2", "e17_2_run"), ("E12.3", "e12_3_run"), ("E12.4", "e12_4_run"), ("E12.6", "e12_6_run"))}
    runs["E17.6"] = ROOT / E176_RUN
    e17c, e15, e14 = plan17(runs["E17"])
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    own = ("E12.10/E12_10_fixed_width.py", "E12.10/E12_10_config.py", "E12.10/E12_10_protocol.md", "E12.10/independent/e1210_check.py", "E12.9/E12_9_more_arrays.py", "E12.9/E12_9_config.py", "E12.8/E12_8_median_time.py", "E12.8/E12_8_config.py",
           "E12.7/E12_7_law_width.py", "E12.7/E12_7_config.py", "E12.6/E12_6_schedule.py", "E12.6/E12_6_config.py", "E12.5/E12_5_intervals.py", "E12.5/E12_5_config.py", "E12.4/E12_4_continuous.py", "E12.4/E12_4_config.py",
           "E12.3/E12_3_confirmation.py", "E12.3/E12_3_config.py", "E12.2/E12_2_policies.py", "E12.2/E12_2_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.9/E17_9_more_arrays.py", "E17.10/E17_10_renewal_interval.py",
           "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py", "E18.6/E18_6_time_to_find.py", "E18.6/E18_6_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in (*runs.values(), old7, old9, run18, old6)] + [runs["E17"] / "limits.csv", runs["E17"] / "partial" / "blocks.json", runs["E12.3"] / "tolerances.csv", runs["E12.4"] / "tolerances.csv", runs["E12.6"] / "limits.csv", old6 / "tolerances.csv"]
                           + sorted((runs["E12.6"] / "records").glob("dev_*.npz")) + [run18 / "partial" / f"{k}_{c}.npz" for k, n in (("use", e.chips_vit), ("dev", e.dev_chips)) for c in range(n)] + sorted((run18 / "records").glob("use_*.npz"))
                           + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    missing = [k for k, v in h0.items() if v is None]
    if missing and not (args.smoke and all("independent" in k for k in missing)):
        print("E12.10: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    dev, use, first = J["blocks"]["dev"], J["blocks"]["use"], {}
    for i, b in enumerate(use):
        first.setdefault(b[0].split(".")[0], i)
    ids = {"resnet": sorted(first.values()) if args.smoke else list(range(len(use)))}
    plan = json.loads(json.dumps({"e12_10": dataclasses.asdict(e), "e18": dataclasses.asdict(C18), "runs": {**{k: v.name for k, v in runs.items()}, "E12.7": old7.name, "E12.9": old9.name, "E18": run18.name, "E18.6": old6.name}, "policies": POLICIES, "against": AGAINST,
                                  "faults": FAULTS, "costly": COSTLY, "burst_faults": BURST_FAULTS, "bursts": BURSTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(POLICIES)} policies, {len(e.t)} ages, {e.chips_resnet} chips of the ResNet-18, {e.chips_vit} of the transformer")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    view, law = e179.all_chips(runs, run_dir / "chips")
    e124._D = e127._D = e17.Design(e17c, e14, e15)
    e18._LIB = e18.compiled()
    D = e186._D = e18._D = e18.Design(C18, e14, e15)
    dev18, use18 = D.tiles()
    ids["vit"], layer, N = [b for b in range(len(use18)) if not args.smoke or b % 10 == 0], [b[0] for b in use], math.prod(e15.eval_runs)
    tol6, T18 = {r["kind"]: r for r in read_csv(old6 / "tolerances.csv")}, e184.Tables(D, dev18, use18, dataclasses.replace(e, n_boot=1), e14)
    common = {"e": e, "e15": e15, "e14": e14, "N": N}
    _S["resnet"] = {**common, "e17c": e17c, "use": use, "ids": ids["resnet"], "chips": e.chips_resnet, "view": view, "law": law, "ages": E126Config().t, "part": [b[0].split(".")[0] for b in use], "replicates": [e129.E129Config().seed_base, 11, 0],
                    "tile_w": np.array([J["tiles"][n] / layer.count(n) for n in layer]), "weight": {s: J["checks"][s] for s in dict.fromkeys(b[0].split(".")[0] for b in use)},
                    "quarter": {s: v[:2] for s, v in e129.quarter_limits(runs["E17"], dev, e17c).items()}, "tol": {s: v["many"] for s, v in e126.tolerances(runs["E12.3"], runs["E12.4"]).items()}}
    _S["vit"] = {**common, "D": D, "dev": dev18, "use": use18, "ids": ids["vit"], "chips": e.chips_vit, "ages": e.t, "part": [e18.kind_of(b[0]) for b in use18], "replicates": [E186Config().seed_base, 11, 1],
                 "tile_w": T18.tile_w, "weight": dict(zip(T18.stages, T18.stage_w)), "quarter": {k: (float(r["probe_quarter_running_sum"]), float(r["probe_quarter_squares"])) for k, r in tol6.items()}, "tol": {k: float(r["verification"]) for k, r in tol6.items()}}
    log.info("networks ready (%.0f s)", time.perf_counter() - t0)

    # limits of the test reads and factors of fixed_equal
    pooled([("dev", b, run_dir) for b in range(len(dev18))] + [("windows", b, run_dir) for b in ids["resnet"]], e, log, t0, worker)
    R, V = _S["resnet"], _S["vit"]
    R["move"] = move_limits(R, np.array([b[0].split(".")[0] for b in dev]), [np.load(runs["E12.6"] / "records" / f"dev_{b}.npz")["far"][0] for b in range(len(dev))])
    V["move"] = move_limits(V, np.array([e18.kind_of(b[0]) for b in dev18]), [np.load(run_dir / "records" / f"dev_{b}.npz")["far"] for b in range(len(dev18))])
    was = {(r["stage"], t): float(r[f"spread_{T_TEST}_{t:g}"]) for r in read_csv(runs["E12.6"] / "limits.csv") if float(r["noise"]) == 0.0 for t in e.t}
    log.info("R0: limits of the test reads in the ResNet-18 equal those of E12.6: %s", all(R["move"][s, t, "tests"] == v for (s, t), v in was.items()))
    Z, X = {b: np.load(run_dir / "records" / f"windows_{b}.npz") for b in ids["resnet"]}, {}
    R["factor"], R["count"] = equal_factors(R, {b: z["level"] for b, z in Z.items()}, {b: z["reported"] for b, z in Z.items()})
    for b in ids["vit"]:                                                      # the healthy windows of these arrays are in the records of E18
        z, L, i = np.load(run18 / "records" / f"use_{b}.npz"), V["quarter"][V["part"][b]], [C18.t.index(t) for t in e.t]
        h, r = z["healthy"][OP][i][:, :e.chips_vit].astype(np.float64), z["rho"][OP][i][:, :e.chips_vit, None, None]
        X[b] = level(h, L), (h[..., 0] / r > L[0]) | (h[..., 1] / r ** 2 > L[1])
    V["factor"], V["count"] = equal_factors(V, {b: x[0] for b, x in X.items()}, {b: x[1] for b, x in X.items()})
    net14.write_csv(run_dir / "limits.csv", [{"network": n, "part": s, "t_rel": t, "running_sum": S["quarter"][s][0], "sum_of_squares": S["quarter"][s][1], "verification": S["tol"][s], "windows": S["count"][s, t][1], "reported_by_quarter": S["count"][s, t][0], "factor": f,
                                              **{f"probe_{p}": S["move"][s, t, p] for p in READS}} for n, S in _S.items() for (s, t), f in S["factor"].items()])
    log.info("limits and factors ready (%.0f s)", time.perf_counter() - t0)

    pooled([(net, b, run_dir) for net in NETS for b in ids[net]], e, log, t0, worker)
    equal = []
    for net, S in _S.items():
        q = {s: [np.load(run_dir / "records" / f"{net}_{b}.npz")["reports"].sum(axis=(1, 3)) for b in ids[net] if S["part"][b] == s] for s in S["weight"]}
        equal += [abs(int(x[ti, 0] - x[ti, 2])) for x in (sum(v) for v in q.values() if v) for ti in range(len(e.t))]
    log.info("healthy windows reported by fixed_equal and by quarter, largest difference in any part and age: %d", max(equal))
    i, names = [E1210Config().t.index(t) for t in e.t], list(POLICIES)
    for net, folder, name, keys, was in (("resnet", old9, "tile", KEYS, {"quarter": e129.POLICIES.index("quarter"), "tests": e129.POLICIES.index("tests")}), ("vit", old6, "tile", (*KEYS, "failed"), {"quarter": list(POLICIES_18).index("quarter")})):
        bad = n = 0
        for b in ids[net]:
            x, y = np.load(run_dir / "records" / f"{net}_{b}.npz"), np.load(folder / "records" / f"{name}_{b}.npz")
            for k in keys:
                ax = 2 if k in ("reports", "failed") else -1
                u, v = np.take(x[k], [names.index(p) for p in was], axis=ax), np.take(y[k][i][:, :_S[net]["chips"]], list(was.values()), axis=ax)
                bad, n = bad + int((u != v).sum()), n + u.size
        log.info("R0: %s, %s against %s: %d of %d values differ", net, " and ".join(was), {"resnet": "E12.9", "vit": "E18.6"}[net], bad, n)
    same = []
    for net in NETS:
        a, b = tile_job(net, ids[net][0]), np.load(run_dir / "records" / f"{net}_{ids[net][0]}.npz")
        same.append(all(np.array_equal(a[k], b[k]) for k in b))
    log.info("R2: the first tile of each network computed again, every record equal: %s", all(same))
    for name, x in tables(run_dir, NETS).items():
        for r in x:
            if name == "primary" or (name == "differences" and r["t_rel"] == e.t_primary) or (name == "cost" and r["part"] == "network") or (name == "found" and r["t_rel"] == e.t_primary and r["fault"] in ("costly", "nine")):
                log.info("%s: %s", name, ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    shutil.rmtree(run_dir / "chips" / "E17")                                   # links only
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
