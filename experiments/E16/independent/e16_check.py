#!/usr/bin/env python3
"""Independent check of an E16 run, written from experiments/E16/E16_protocol.md and the plan; the
experiment code of E16, E15.1, E15 and E14 is not used. Network, inputs, arrays, statistics and the
arithmetic of the tables are those of the independent checks of E14.1, E15 and E15.1.

  A  plan, hashed inputs and files of the run
  B  every condition of some arrays rebuilt: devices, departures, renewals, windows
  C  every table from the records, with own intervals for a part of the rows

    python experiments/E16/independent/e16_check.py --run results/E16/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))] + \
    [str(REPO / "experiments" / n / "independent") for n in ("E14.1", "E15", "E15.1")]
from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E14_config import E14Config  # noqa: E402
import E15_config as plan15  # noqa: E402
import E15_1_config as plan151  # noqa: E402
import E16_config as plan_file  # noqa: E402
import e141_check as base  # noqa: E402
import e15_check as c15  # noqa: E402
import e151_check as c151  # noqa: E402
from e141_check import bca, force_bit, line, read_csv, same, ss, to_code  # noqa: E402
from e15_check import at_least, exact_limit, hit, order_quantile, resample, steps, window_pair  # noqa: E402

FAULTS, OFFS, POS = plan15.FAULTS, plan151.OFFSETS, c151.POS
RULE_NAMES = [r[0] for r in plan_file.RULES]


class Chip(c151.Device):
    """The array of E15.1's check with the departures of one condition."""

    def __init__(self, W, Xl, cond, e, e16, seq, extra, g_ref):
        dev = MODELS[cond.get("model", "hermes1")]
        super().__init__(W, Xl, dev, e, seq, g_ref)
        self.c, x = cond, np.random.default_rng(extra)
        self.x = x
        V = np.hstack([W, np.clip(W.reshape(128, -1, 16).mean(axis=2), -1, 1)])
        tn = 0.05 + 0.95 * np.where(V < 0, -V, 0)
        n = V.shape[1]
        if "shared" in cond:
            a, b = math.sqrt(1 - cond["shared"]), math.sqrt(cond["shared"])
            out = []
            for g, nu, t in ((self.gp, self.np_, self.tp), (self.gn, self.nn_, tn)):
                z = x.standard_normal((2, n))
                mu, sd = dev.nu_params(t)
                out += [np.maximum(a * g + (1 - a) * t + b * dev.sigma_prog(t) * z[0], 0), np.abs(a * nu + (1 - a) * mu + b * sd * z[1])]
            self.gp, self.np_, self.gn, self.nn_ = out
        if "unconverged" in cond:
            res = []
            for g in (self.gp, self.gn):
                lost = x.random(V.shape) < cond["unconverged"]
                other = x.random(V.shape)
                res.append(np.where(lost, other, g))
            self.gp, self.gn = res
        self.gain = 1 + cond.get("gain", 0) * x.standard_normal(n)
        self.dT, self.sc, self.rho, self.last = 0.0, 1.0, None, None
        if "dT" in cond:
            self.Ea = [e16.ea_amorphous * (1 - t) + e16.ea_crystalline * t + e16.ea_spread * x.standard_normal(V.shape) for t in (self.tp, tn)]
        self.T0 = e16.T0
        self.new_offsets()

    def new_offsets(self):
        n = self.C + self.K
        self.o = self.c["offset"] * self.q * self.x.standard_normal(n) if "offset" in self.c else np.zeros(n)
        if self.c.get("zero"):
            z = self.codes(np.zeros((1, n)))
            self.z0 = z[1], self.total(z[0])
        else:
            self.z0 = 0, 0

    def codes(self, y, col=None):
        """Codes of all columns, or of one column."""
        g, o = (self.gain, self.o) if col is None else (self.gain[col], self.o[col])
        v = y * (self.sc * g)
        if "compress" in self.c:
            v = v - v * (self.c["compress"] * (v / (128 * self.q)) ** 2)
        v = v + o
        if col is not None:
            return to_code(v, self.q / 4, 10) if col >= self.C else to_code(v, self.q, 8)
        return to_code(v[:, :self.C], self.q, 8), to_code(v[:, self.C:], self.q / 4, 10)

    def state(self, t, g):
        z = g.standard_normal((2,) + self.gp.shape)
        if self.rho is None:
            self.last = z
        elif self.rho:
            z = self.rho * self.last + math.sqrt(1 - self.rho ** 2) * z
        w = self.c.get("noise_white", 0.0)
        f = float(self.dev.read_factor(t))
        out = []
        for k, (gg, nu) in enumerate(((self.gp, self.np_), (self.gn, self.nn_))):
            d = self.dev.drifted(gg, nu, t)
            q = self.dev.q_read(gg) * f
            r = np.maximum(d * (1 + math.sqrt(1 - w) * q * z[k]), 0)
            h = np.exp(-self.Ea[k] / 8.617333e-5 * (1 / (self.T0 + self.dT) - 1 / self.T0)) if self.dT else 1.0
            out.append((r * h, w * (d * q * h) ** 2))
        return out

    def raw(self, X, S):
        (rp, vp), (rn, vn) = S
        z = self.x.standard_normal((len(X), self.C + self.K)) if "noise_white" in self.c else None
        y = X @ (rp - rn)
        return (y if z is None else y + np.sqrt((X * X) @ (vp + vn)) * z), z

    def out(self, X, S, wh, g):
        y, z = self.raw(X, S)
        cd, ck = self.codes(y)
        return cd, ck, z

    def net(self, cd, ck):
        """Checksum code and group sum after the zero-input read."""
        return ck - self.z0[0], self.total(cd) - self.z0[1]

    def renewal(self, t, Xl, Xt, wh, g):
        """As in the check of E15.1, with the zero-input read subtracted and the correlations of the states."""
        self.new_offsets()
        self.rho = None
        S = self.state(t, g)
        self.rho = self.c.get("noise_corr", (0, 0))[0]

        def shot(v):
            cd, ck, _ = self.out(v[None], S, wh, g)
            a, b = self.net(cd, ck)
            return self.q / 16 * (4 * a - b)[0], self.q * np.abs(cd).sum(), self.q / 16 * b[0]
        d, y, s = shot(self.p)
        k = {"p1": d, "kap": self.kap / y}
        k["dig"] = self.p @ self.U - k["kap"] * s
        k["p4"] = []
        for v in self.D4:
            tot = np.zeros(self.K)
            for sg in (1, -1):
                part = np.where(sg * v > 0, sg * v, 0.0)
                if part.max() > 1e-9:
                    b = self.dac(part)
                    tot = tot + sg * (part @ part) / (b @ part) * shot(b)[0]
            k["p4"].append(tot)
        cd, ck, _ = self.out(Xl, S, wh, g)
        a, b = self.net(cd, ck)
        lam = math.sqrt(self.e.ridge * (Xl ** 2).sum() / self.R)
        k["rows"] = np.linalg.lstsq(np.vstack([Xl, lam * np.eye(self.R)]), np.vstack([self.q / 16 * (4 * a - b), np.zeros((self.R, self.K))]),
                                    rcond=None)[0]
        cd, ck, _ = self.out(Xt, self.state(t, g), wh, g)
        a, b = self.net(cd, ck)
        k["ms"] = np.array([np.mean(v ** 2, axis=0) for v in self.after(Xt, a, b, k, None)])[POS]
        return k

    def level(self, t):
        cd, _, _ = self.out(self.p[None], self.state(t, self.x), False, None)
        return np.abs(cd).sum()

    def working(self, t, Xl, Xt, k, g):
        self.new_offsets()
        self.rho, self.dT = self.c.get("noise_corr", (0, 0))[1], self.c.get("dT", 0.0)
        S = self.state(t, g)
        self.rho = 0
        if self.c.get("rescale"):
            self.dT = 0.0
            ref = self.level(max(t / 2, 1.0))
            self.dT = self.c["dT"]
            for _ in range(3):
                self.sc = self.sc * ref / self.level(t)
        if self.c.get("renew"):
            k = self.renewal(t, Xl, Xt, False, self.x)
            self.new_offsets()
        return S, k

    def broken(self, X, S, wh, z, cd, ck, site):
        (rp, vp), (rn, vn) = S
        g, i1, j1, i8, j8, pol = site
        A, B = np.zeros((len(X), len(FAULTS)), np.int64), np.zeros((len(X), len(FAULTS)), np.int64)
        for fi, f in enumerate(FAULTS):
            G, k = cd[:, 16 * g:16 * g + 16].copy(), ck[:, g].copy()
            if f[:3] == "adc":
                G[:, j1] = force_bit(G[:, j1], int(f[4]), int(f[6]))
            else:
                where = {"data_line_open": [(None, j1)], "data_pair_open": [(None, j1)], "checksum_line_open": [(None, 16)],
                         "checksum_device_stuck": [(i1, 16)], "data_group8_stuck": list(zip(i8, j8))}[f]
                for j in {b for _, b in where}:
                    a = self.C + g if j == 16 else 16 * g + j
                    P, N, VP, VN = (m[:, a].copy() for m in (rp, rn, vp, vn))
                    for i, b in where:
                        if b != j:
                            continue
                        if i is None:
                            if pol == 0 or f == "data_pair_open":
                                P[:], VP[:] = 0, 0
                            if pol == 1 or f == "data_pair_open":
                                N[:], VN[:] = 0, 0
                        else:
                            P[i], VP[i] = (1.0 if self.tp[i, a] < 0.525 else 0.05), 0
                    y = X @ (P - N)
                    if z is not None:
                        y = y + np.sqrt((X * X) @ (VP + VN)) * z[:, a]
                    if j == 16:
                        k = self.codes(y, a)
                    else:
                        G[:, j] = self.codes(y, a)
            A[:, fi], B[:, fi] = k, G.sum(axis=1)
        if self.c.get("zero"):
            A, B = A - self.z0[0][0, g], B - self.z0[1][0, g]
        return A, B


def rebuild(b, d, inp, run, limits, e, e151, e16, g_ref):
    Z = dict(np.load(run / "records" / f"block_{b}.npz"))
    W = inp.weights(b)
    Xa, Xe = inp.of("Xl", b, d), inp.of("Xe", b, d)
    Xl, Xt = Xa[:e.n_learn], Xa[e.n_learn:]
    cnt = {}

    def note(k, a, r, tol):
        a, r = np.asarray(a, float), np.asarray(r, float)
        c = cnt.setdefault(k, [0, 0])
        c[0], c[1] = c[0] + a.size, c[1] + int((np.abs(a - r) > tol * np.maximum(np.abs(a), np.abs(r))).sum())
    for ci, (_, cond) in enumerate(plan_file.CONDITIONS):
        A = Chip(W, Xl, cond, e, e16, ss(e151.seed_base, 1, b, d), ss(e16.seed_base, 1, b, d, ci), g_ref)
        rf = np.random.default_rng(ss(e151.seed_base, 3, 1, b, d))
        g, i1, j1 = int(rf.integers(A.K)), int(rf.integers(128)), int(rf.integers(16))
        cells = rf.choice(128 * 16, size=8, replace=False)
        site = (g, i1, j1, cells // 16, cells % 16, (b + d) % 2)
        gen, first = A.gen[0], None
        for ti, t in enumerate(e16.t):
            kr = A.renewal(max(t / 2, 1.0), Xl, Xt, False, gen)
            first = kr if first is None else first
            S, kr = A.working(t, Xl, Xt, kr, gen)
            cd, ck, z = A.out(Xe, S, False, None)
            fk, fs = A.broken(Xe, S, False, z, cd, ck, site)
            a, s = A.net(cd, ck)
            h, f = A.after(Xe, a, s, kr, None), A.after(Xe, fk, fs, kr, g)
            note("mean squares per group at the renewal and in use", [kr["ms"], [np.mean(h[p] ** 2, axis=0) for p in POS]],
                 [Z["ms"][ci, ti, d], Z["ms_use"][ci, ti, d]], 1e-8)
            note("scale of the outputs, clipped codes", [A.sc, np.mean((cd == -128) | (cd == 127))], [Z["scale"][ci, ti, d], Z["clip"][ci, ti, d]], 1e-10)
            for ri, (_, on, sp, when) in enumerate(plan_file.RULES):
                o = OFFS.index(on)
                q = c151.spread((first if when == "t0" else kr)["ms"][o], sp)
                l0, l1 = limits[(sp, on)]
                for part, u, s_ in (("healthy", h, q), ("faulty", f, q[g])):
                    x, y = window_pair(u[POS[o]] / s_)
                    note(f"windows, {part} groups", np.maximum(x / l0, np.sqrt(y / l1)), Z[part][ci, ri, ti, d], 1e-5)
            A.dT, A.sc = 0.0, 1.0
    for k, (n, bad) in cnt.items():
        line(f"B block {b} draw {d}, {len(plan_file.CONDITIONS)} conditions: {k}", n, bad)


def tables(run, e16, nb, log):
    names, rules, M, tp = [c[0] for c in plan_file.CONDITIONS], RULE_NAMES, plan_file.MAIN, e16.t_primary
    Z = [dict(np.load(run / "records" / f"block_{b}.npz")) for b in range(nb)]
    key = lambda r: (r["condition"], r["rule"], float(r["t_rel"]))  # noqa: E731
    fpr, nine = {key(r): r for r in read_csv(run / "fpr.csv")}, {key(r): r for r in read_csv(run / "nine.csv")}
    det = {key(r) + (r["fault"],): r for r in read_csv(run / "detection.csv")}
    idx = np.random.default_rng(ss(e16.seed_base, 11, nb)).integers(0, nb, (e16.n_boot, nb))
    cut = lambda v: (v[1:1 + e16.n_boot], v[0], v[1 + e16.n_boot:])  # noqa: E731
    some = np.random.default_rng(16).random(len(fpr)) < 0.08
    line("C tables: one row per condition, rule, age (and fault)", None, int(len(fpr) != len(names) * len(rules) * len(e16.t)
                                                                            or len(nine) != len(fpr) or len(det) != 13 * len(fpr)))
    est, eg, iv, ig, rate = [], [], [], [], {}
    base_boot = {}
    todo = sorted(range(len(fpr)), key=lambda i: list(fpr)[i][0] != "base")                      # base first
    harm = [f for f in FAULTS if f == "data_line_open" or f[:3] == "adc"]
    for i in todo:
        kk = list(fpr)[i]
        r, ci, ri, ti = fpr[kk], names.index(kk[0]), rules.index(kk[1]), e16.t.index(kk[2])
        H = np.stack([at_least(steps(z["healthy"][ci, ri, ti], "mr"), 1001) for z in Z])
        F = {f: np.stack([at_least(steps(z["faulty"][ci, ri, ti][..., fi], "mr"), 1001) for z in Z]) for fi, f in enumerate(FAULTS)}
        k, g = exact_limit(H.sum(axis=0)[None], e16.alpha_window)
        est += [H[:, 100].sum() / H[:, 0].sum(), (H[:, 100] / H[:, 0]).max(), k[0], g[0]]
        eg += [float(r[c]) for c in ("window_rate", "window_rate_block_max", "k_matched", "g_matched")]
        p = {f: (hit(F[f].sum(axis=0)[None], k, g)[0], F[f][:, 100].sum() / F[f][:, 0].sum()) for f in FAULTS}
        for f in FAULTS:
            est += list(p[f])
            eg += [float(det[kk + (f,)][c]) for c in ("power", "power_t0_limits")]
        est += [np.mean([p[f][0] for f in harm]), np.mean([p[f][1] for f in harm])]
        eg += [float(nine[kk][c]) for c in ("power", "power_t0_limits")]
        prim = kk[1] == M and kk[2] == tp and kk[0] in plan_file.PRIMARY
        if some[i] or prim or kk[0] == "base":
            HR = resample(H, idx)
            kb, gb = exact_limit(HR, e16.alpha_window)
            w = HR[:, 100] / HR[:, 0]
            rate[kk] = w
            iv += bca(*cut(w))[:2]
            ig += [float(r["window_rate_lo"]), float(r["window_rate_hi"])]
            both = [np.zeros(len(HR)), np.zeros(len(HR))]
            for f in FAULTS:
                FR = resample(F[f], idx)
                v = hit(FR, kb, gb), FR[:, 100] / FR[:, 0]
                for x, c in zip(v, ("power", "power_t0_limits")):
                    iv += bca(*cut(x))[:2]
                    ig += [float(det[kk + (f,)][c + s]) for s in ("_lo", "_hi")]
                if f in harm:
                    both = [x + y for x, y in zip(both, v)]
            both = [x / 9 for x in both]
            if kk[0] == "base":
                base_boot[kk[1:]] = both[0]
            for x, c in zip(both + [both[0] - base_boot[kk[1:]]], ("power", "power_t0_limits", "power_minus_base")):
                if c == "power_minus_base" and kk[0] == "base":
                    continue
                iv += bca(*cut(x))[:2]
                ig += [float(nine[kk][c + s]) for s in ("_lo", "_hi")]
    same("C fpr.csv, detection.csv, nine.csv: every estimate and matched limit", est, eg, 1e-9)
    same("C fpr.csv, detection.csv, nine.csv: intervals of the rows drawn, of the base and of the primary claims", iv, ig, 1e-8)
    exp, got = [], []
    for r in read_csv(run / "spread.csv"):
        ci, ti, oi = names.index(r["condition"]), e16.t.index(float(r["t_rel"])), OFFS.index(r["offset"])
        mean = lambda z, k, i, j, o: z[k][i, j, :, o].sum(axis=1) / z[k].shape[-1]  # noqa: E731
        a = np.concatenate([(mean(z, "ms_use", ci, ti, oi) / mean(z, "ms", ci, ti, oi)) ** 0.5 for z in Z])
        b = np.concatenate([(mean(z, "ms_use", ci, ti, oi) / mean(z, "ms_use", 0, 0, 0)) ** 0.5 for z in Z])
        exp += [order_quantile(a, 0.5), order_quantile(a, 0.9), order_quantile(b, 0.5), order_quantile([z["scale"][ci, ti] for z in Z], 0.5),
                max(z["clip"][ci, ti].max() for z in Z)]
        got += [float(r[c]) for c in ("spread_over_measured", "spread_over_measured_p90", "spread_over_residual_of_base_at_t0", "scale", "clip_max")]
    same("C spread.csv", exp, got, 1e-9)
    res = [(v[0] - 0.01,) + bca(v[1:1 + e16.n_boot] - 0.01, v[0] - 0.01, v[1 + e16.n_boot:] - 0.01)
           for v in (rate[(c, M, tp)] for c in plan_file.PRIMARY)]
    ps = np.array([r[3] for r in res])
    adj, top = np.zeros(len(ps)), 0.0
    for i, j in enumerate(np.argsort(ps, kind="stable")):
        top = max(top, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = top
    rows = read_csv(run / "primary.csv")
    same("C primary.csv: estimates, intervals, p, Holm", [list(r) + [a] for r, a in zip(res, adj)],
         [[float(r[k]) for k in ("estimate", "lo", "hi", "p", "p_holm")] for r in rows], 1e-8)
    line("C run log: the lines of the primary claims equal primary.csv", len(rows), sum(
        f"{r['id']} {r['claim']}: {float(r['estimate']):+.4f} ({float(r['lo']):+.4f} to {float(r['hi']):+.4f}), p {float(r['p']):.4f}, Holm {float(r['p_holm']):.4f}"
        not in log for r in rows))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    t0 = time.time()
    run = Path(a.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    as_tuple = lambda v: tuple(map(as_tuple, v)) if isinstance(v, list) else v  # noqa: E731
    make = lambda cls, k: cls(**{x: as_tuple(v) for x, v in P[k].items()})  # noqa: E731
    e16, e151, e, e14 = make(plan_file.E16Config, "e16"), make(plan151.E151Config, "e15_1"), make(plan15.E15Config, "e15"), make(E14Config, "e14")
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    line("A plan: conditions, rules, primary conditions, limits equal the plan file", None, int(not (
        P["conditions"] == j(plan_file.CONDITIONS) and P["rules"] == j(plan_file.RULES) and P["primary"] == j(plan_file.PRIMARY)
        and P["main"] == plan_file.MAIN and P["limits"] == plan_file.LIMITS)))
    if not P["smoke"]:
        line("A plan: parameters equal the plan files", None, int(any(j(dataclasses.asdict(c())) != P[k] for c, k in (
            (plan_file.E16Config, "e16"), (plan151.E151Config, "e15_1"), (plan15.E15Config, "e15"), (E14Config, "e14")))))
    inp = {k: v for k, v in cfg["input_sha256"].items() if not (P["smoke"] and k.endswith(".md"))}
    bad = [k for k, v in inp.items() if not same_version(REPO, k, v)]
    line("A hashed inputs of config.json equal the files or a version of them in the history", len(inp), len(bad), note=", ".join(bad))
    want = run / "partial" / ("prep_dev.npz" if P["smoke"] else "prep_fresh.npz")
    if (run / "partial" / "prep.npz").exists() and not want.exists():
        want.symlink_to("prep.npz")
    inps = c15.Inputs(0, e, e14, run) if P["smoke"] else c151.Fresh(e151, e, e14, run, 8)
    nb = len(inps.blocks)
    line("A records of every block present", nb, sum(not (run / "records" / f"block_{b}.npz").exists() for b in range(nb)))
    limits = {(r["spread"], r["offset"]): (float(r["running_sum"]), float(r["sum_of_squares"])) for r in read_csv(REPO / plan_file.LIMITS)
              if r["read"] == "state"}
    for b, d in ([(0, 0), (nb - 1, 1)] if P["smoke"] else [(3, 0), (27, 3), (nb - 5, 1)]):
        rebuild(b, d, inps, run, limits, e, e151, e16, E9Config().g_ref)
    log = (REPO / "logs" / "E16" / f"E16_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    line("A run log: R2 reports equality", 1, 1 - log.count("every record equal: True"))
    if not P["smoke"]:
        line("A run log: R0, the condition base equals E15.1's records", 1, int(" window values, 0 differ" not in log))
    tables(run, e16, nb, log)
    base.LINES.append(f"R3 independent check: {'PASS' if not base.FAIL else 'FAIL'}")
    print(base.LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E16 run {cfg['runstamp']}\n" + "\n".join(base.LINES) + "\n", encoding="utf-8")
    return 0 if not base.FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
