#!/usr/bin/env python3
"""Independent check of an E14.2 run, written from experiments/E14.2/E14_2_protocol.md and the plan;
the experiment code of E14.2, E15.1, E15, E14.1 and E14 is not used. Network, inputs, arrays,
statistics and the arithmetic of the tables are those of the independent checks of E14.1, E15 and
E15.1.

  A  plan, hashed inputs and files of the run
  B  the comparisons of some development arrays; some arrays with every fault, in use, at the renewal
     and after it; predictions of the network with one fault in every tile
  C  every table from the records, with own intervals for a part of the rows

    python experiments/E14.2/independent/e142_check.py --run results/E14.2/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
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
from E14_1_config import E141Config  # noqa: E402
import E15_config as plan15  # noqa: E402
import E15_1_config as plan151  # noqa: E402
import E14_2_config as plan_file  # noqa: E402
import e141_check as base  # noqa: E402
import e15_check as c15  # noqa: E402
import e151_check as c151  # noqa: E402
from e141_check import agree, bca, force_bit, line, read_csv, same, ss, to_code  # noqa: E402
from e15_check import at_least, exact_limit, hit, order_quantile, resample, steps, window_pair  # noqa: E402

FAULTS, OFFS, POS = plan_file.FAULTS, plan151.OFFSETS, c151.POS
RULES = [next(r for r in plan151.RULES if r[0] == n) for n in plan_file.RULES]


class Chip(c151.Device):
    """The array of E15.1's check whose columns, converters and rows can have a fault."""
    f = None
    given = None

    def place(self, b, d, e151, e142):
        r = np.random.default_rng(ss(e151.seed_base, 3, 1, b, d))
        self.g, self.i1, self.j1 = int(r.integers(self.K)), int(r.integers(128)), int(r.integers(16))
        cells = r.choice(2048, size=8, replace=False)
        self.cells, self.pol = [(c // 16, c % 16) for c in cells], (b + d) % 2
        self.j2 = (self.j1 + 1 + int(np.random.default_rng(ss(e142.seed_base, 3, b, d)).integers(15))) % 16

    def state(self, t, g):
        if self.given is not None:
            return self.given.pop(0)
        s = super().state(t, g)
        self.seen.append(s)
        return s

    def out(self, X, S, wh, g):
        """Codes with the present fault, from the conductances of every column that it touches."""
        _, _, rp, rn, _, _ = S
        f, C, k = self.f, self.C, 16 * getattr(self, "g", 0)
        P, N, a1 = rp, rn, k + getattr(self, "j1", 0)
        ck = C + getattr(self, "g", 0)
        if f and (f.endswith("_open") or f in ("data_line_half", "line_and_adc_5_1", "word_line_break") or "device" in f or "group8" in f):
            P, N = rp.copy(), rn.copy()
            part = P if getattr(self, "pol", 0) == 0 else N
            if f in ("data_line_open", "two_lines_open", "line_and_adc_5_1"):
                part[:, a1] = 0
            if f == "two_lines_open":
                part[:, k + self.j2] = 0
            if f == "data_line_half":
                part[64:, a1] = 0
            if f == "checksum_line_open":
                part[:, ck] = 0
            if f == "data_pair_open":
                P[:, a1] = N[:, a1] = 0
            if f == "checksum_pair_open":
                P[:, ck] = N[:, ck] = 0
            if f == "word_line_open":
                P[self.i1] = N[self.i1] = 0
            if f == "word_line_break":
                P[self.i1, C:] = N[self.i1, C:] = 0
            where = {"data_device_stuck": [(self.i1, a1)], "checksum_device_stuck": [(self.i1, ck)],
                     "data_group8_stuck": [(i, k + j) for i, j in self.cells]}.get(f, [])
            for i, a in where:
                P[i, a] = 1.0 if self.tp[i, a] < 0.525 else 0.05
        if f in ("dac_7_1", "dac_7_0"):
            X = X.copy()
            c = np.round(X[:, self.i1] * 255)
            top = c >= 128
            X[:, self.i1] = np.where(top, c, c + 128) / 255 if f == "dac_7_1" else np.where(top, c - 128, c) / 255
        y = X @ (P - N)
        if f == "data_short":
            b = a1 + 1 if self.j1 < 15 else a1 - 1
            y[:, [a1, b]] = y[:, [a1, b]].mean(axis=1, keepdims=True)
        if f and f[:7] == "offset_":
            y[:, a1] = y[:, a1] + int(f[7:]) * self.q
        if f and f[:5] == "gain_":
            y[:, a1] = y[:, a1] * (1 - int(f[5:]) / 100)
        cd, kd = to_code(y[:, :C], self.q, 8), to_code(y[:, C:], self.q / 4, 10)
        if f == "data_dead":
            cd[:, a1] = 0
        if f and f[:4] == "adc_":
            cd[:, a1] = force_bit(cd[:, a1], int(f[4]), int(f[6]))
        if f == "line_and_adc_5_1":
            cd[:, k + self.j2] = force_bit(cd[:, k + self.j2], 5, 1)
        if f and f[:6] == "ckadc_":
            b = int(f[6])
            c = kd[:, ck - C]
            u = np.where(c < 0, c + 1024, c)
            u = np.where((u // 2 ** b) % 2 == 0, u + 2 ** b, u)
            kd[:, ck - C] = np.where(u >= 512, u - 1024, u)
        return cd, kd, None

    def renew(self, t, Xl, Xt, g, states=None):
        self.seen, self.given = [], None if states is None else list(states)
        k = self.renewal(t, Xl, Xt, False, g)
        self.given = None
        states = self.seen if states is None else states
        k["code"] = self.out(self.p[None], states[0], False, None)[0][0].astype(float)
        z = self.out(np.zeros((1, 128)), states[0], False, None)
        k["zero"] = max(np.abs(z[0]).max(), np.abs(z[1]).max() / 4)
        return k, states


def compare(k1, k0, W):
    s = c151.spread(k0["ms"][OFFS.index("p1")], "shrunk")
    a, b = k1["code"], k0["code"]
    d = a - (a * b).sum() / (b * b).sum() * b
    norm = np.sqrt((W ** 2).sum(axis=1))
    row = max(abs((w * d).sum()) / n for w, n in zip(W, norm) if n > 0)
    return [np.max(np.abs(k1["p1"] - k0["p1"]) / s), np.max(k1["ms"][1] / k0["ms"][1]), np.max(np.abs(d)) / np.mean(np.abs(b)),
            row / (np.sqrt(np.median(d * d) / 0.455) + 0.3)]


def decide(A, X, S, k, L, g=None):
    cd, ck, _ = A.out(X, S, False, None)
    u = A.after(X, ck, A.total(cd), k, None)
    out = []
    for _, on, sp in RULES:
        o = OFFS.index(on)
        v = u[POS[o]] / c151.spread(k["ms"][o], sp)
        x, y = window_pair(v if g is None else v[:, [g]])
        out.append(np.maximum(x / L[(sp, on)][0], np.sqrt(y / L[(sp, on)][1])))
    return np.array(out)


def rebuild(b, d, inp, run, L, e, e151, e142, dev, g_ref, some):
    Z = dict(np.load(run / "records" / f"block_{b}.npz"))
    W = inp.weights(b)
    Xa, Xe = inp.of("Xl", b, d), inp.of("Xe", b, d)
    Xl, Xt = Xa[:e.n_learn], Xa[e.n_learn:]
    A = Chip(W, Xl, dev, e, ss(e151.seed_base, 1, b, d), g_ref)
    A.place(b, d, e151, e142)
    A.seen = []
    gen, cnt = A.gen[0], {}

    def note(k, a, r, tol):
        a, r = np.asarray(a, float), np.asarray(r, float)
        c = cnt.setdefault(k, [0, 0])
        c[0], c[1] = c[0] + a.size, c[1] + int((np.abs(a - r) > tol * np.maximum(np.abs(a), np.abs(r))).sum())
    for ti, t in enumerate(e142.t):
        k0, _ = A.renew(max(t / 2, 1.0), Xl, Xt, gen)
        S = A.state(t, gen)
        note("windows, healthy groups", decide(A, Xe, S, k0, L), Z["healthy"][:, ti, d], 1e-5)
        k1, states = A.renew(t, Xl, Xt, gen)
        S1 = A.state(t, gen)
        note("comparison of the renewals, no fault", compare(k1, k0, W), Z["compare"][ti, d, 0], 1e-8)
        for fi, f in enumerate(FAULTS):
            if not some[fi]:
                continue
            A.f = f
            note("windows, group with a fault", decide(A, Xe, S, k0, L, A.g)[..., 0], Z["faulty"][:, ti, d, :, fi], 1e-5)
            kf, _ = A.renew(t, Xl, Xt, gen, states)
            note("comparison of the renewals, fault", compare(kf, k0, W) + [kf["zero"]], [*Z["compare"][ti, d, fi + 1], Z["zero"][ti, d, fi + 1]], 1e-8)
            note("windows after a renewal with the fault", decide(A, Xe, S1, kf, L, A.g)[..., 0], Z["absorbed"][:, ti, d, :, fi], 1e-5)
            A.f = None
    for k, (n, bad) in cnt.items():
        line(f"B block {b} draw {d}, {int(sum(some))} faults: {k}", n, bad)


class Tiles(base.Tiles):
    """E14.1's digitized network with the fault classes added here, one in every tile."""

    def conv_with(self, fault, sites):
        def f(n, v):
            X, sh = self.rows(n, v)
            M = self.P[n] - self.N[n]
            y = np.zeros((len(X), M.shape[1]), np.float32)
            for a in range(0, M.shape[0], 128):
                q = np.array([self.top[(n, a // 128, j // 128)] / 128 for j in range(M.shape[1])]).astype(np.float32)
                Xa, Ma = X[:, a:a + 128], M[a:a + 128]
                p = Xa @ Ma
                dead = []
                for k, (ra, j) in enumerate(sites.get(n, ())):
                    if ra != a // 128:
                        continue
                    if fault == "data_line_half":
                        half = Xa.shape[1] // 2
                        keep = Ma[:, j].copy()
                        keep[half:] = -self.N[n][a:a + 128, j][half:] if k % 2 == 0 else self.P[n][a:a + 128, j][half:]
                        p[:, j] = Xa @ keep
                    elif fault == "data_dead":
                        dead.append(j)
                    elif fault == "data_short":
                        j2 = j + 1 if j % 16 != 15 and j + 1 < M.shape[1] else j - 1
                        p[:, [j, j2]] = p[:, [j, j2]].mean(axis=1, keepdims=True)
                    elif fault[:7] == "offset_":
                        p[:, j] += int(fault[7:]) * q[j]
                    elif fault[:5] == "gain_":
                        p[:, j] *= 1 - int(fault[5:]) / 100
                    else:
                        i, b0 = (7 * j + 3) % Xa.shape[1], j // 128 * 128
                        full = 127 if n == "conv1" else 255
                        c = np.round(Xa[:, i] / self.aq[n] * full)
                        if fault == "word_line_open":
                            new = np.zeros_like(c)
                        elif n == "conv1":
                            new = np.where(c >= 0, c - 128, c) if fault == "dac_7_1" else np.where(c < 0, c + 128, c)
                        else:
                            new = np.where(c < 128, c + 128, c) if fault == "dac_7_1" else np.where(c >= 128, c - 128, c)
                        p[:, b0:b0 + 128] += np.outer((new - c) / full * self.aq[n], Ma[i, b0:b0 + 128]).astype(np.float32)
                c = np.clip(np.rint(p / q), -128, 127)
                c[:, dead] = 0
                y += (c * q).astype(np.float32)
            return self.done(n, y, sh)
        return f


def tables(run, e, nd, nb, seeds, log):
    R, M, tp = plan_file.RULES, plan_file.MAIN, e.t_primary
    dev = np.concatenate([np.load(run / "records" / f"dev_{b}.npz")["compare"].reshape(-1, 4) for b in range(nd)])
    lim = np.array([order_quantile(dev[:, i], 1 - e.alpha_renewal / 4) for i in range(4)])
    rows = read_csv(run / "renewal_limits.csv")
    same("C renewal_limits.csv", lim, [float(r["limit"]) for r in rows], 1e-12)
    Z = [dict(np.load(run / "records" / f"block_{b}.npz")) for b in range(nb)]
    idx = np.random.default_rng(ss(e.seed_base, 11, nb)).integers(0, nb, (e.n_boot, nb))
    cut = lambda v: (v[1:1 + e.n_boot], v[0], v[1 + e.n_boot:])  # noqa: E731

    def mean(x):
        """Mean over blocks of the blocks' means: the sample, the replicates, without one block."""
        x = np.asarray(x, float).reshape(nb, -1).sum(axis=1) / (np.asarray(x).size // nb)
        return np.concatenate([[x.sum() / nb], x[idx].sum(axis=1) / nb, (x.sum() - x) / (nb - 1)])
    H = {float(r["t_rel"]): r for r in read_csv(run / "healthy.csv")}
    F = {(r["fault"], float(r["t_rel"])): r for r in read_csv(run / "faults.csv")}
    line("C tables: one row per age, and per fault and age", None, int((len(H), len(F)) != (len(e.t), len(e.t) * len(FAULTS))))
    some = np.random.default_rng(142).random(len(F)) < 0.25
    est, eg, iv, ig, keep = [], [], [], [], {}
    main = R.index(M)

    def add(r, tag, v, with_ci=True):
        est.append(v[0])
        eg.append(float(r[tag]))
        if with_ci:
            iv.extend(bca(*cut(v))[:2])
            ig.extend([float(r[tag + "_lo"]), float(r[tag + "_hi"])])
    for ti, t in enumerate(e.t):
        r = H[t]
        mk = []
        for ri, name in enumerate(R):
            T = resample(np.stack([at_least(steps(z["healthy"][ri, ti], "mr"), 1001) for z in Z]), idx)
            mk.append(exact_limit(T, e.alpha_window))
            add(r, f"window_rate_{name}", T[:, 100] / T[:, 0])
        rep = np.stack([z["compare"][ti] > lim for z in Z])
        zero = np.stack([z["zero"][ti] > e.zero_steps for z in Z])
        found = rep.any(axis=-1) | zero
        keep["none"] = mean(found[:, :, 0]) if t == tp else keep.get("none")
        add(r, "renewal_rate", mean(found[:, :, 0]))
        per = np.array([((z["healthy"][main, ti] >= 1).mean(axis=1) >= e.persistent).mean() for z in Z])
        add(r, "persistent_groups", mean(per))
        for ci, c in enumerate(plan_file.RENEWAL):
            est.append(rep[:, :, 0, ci].mean())
            eg.append(float(r[f"renewal_rate_{c}"]))
        for fi, f in enumerate(FAULTS):
            r = F[(f, t)]
            need = t == tp and f in ("data_line_open", "word_line_open", "adc_5_1")
            ci_too = bool(some[list(F).index((f, t))]) or need
            for ri, name in enumerate(R):
                for part, tag in (("faulty", "in_use"), ("absorbed", "after_renewal")):
                    C = np.stack([at_least(steps(z[part][ri, ti][..., fi], "mr"), 1001) for z in Z])
                    T = resample(C, idx) if ci_too else C.sum(axis=0)[None]
                    k, g = mk[ri]
                    v = hit(T, k[:len(T)], g[:len(T)])
                    add(r, f"{tag}_{name}", v, ci_too)
                    if need and ri == main:
                        keep[(f, tag)] = v
            often = np.stack([(z["faulty"][main, ti][..., fi] >= 1).mean(axis=1) >= e.persistent for z in Z])
            for tag, x in (("renewal", found[:, :, fi + 1]), ("persistent", often), ("either", often | found[:, :, fi + 1])):
                add(r, tag, mean(x), ci_too)
                if need:
                    keep[(f, tag)] = mean(x)
            est += [rep[:, :, fi + 1, ci].mean() for ci in range(4)] + [zero[:, :, fi + 1].mean(), np.mean([z["changed"][ti, :, fi].mean() for z in Z])]
            eg += [float(r[f"renewal_{c}"]) for c in plan_file.RENEWAL] + [float(r["renewal_zero"]), float(r["inferences_changed"])]
    same("C healthy.csv, faults.csv: every estimate", est, eg, 1e-9)
    same("C healthy.csv, faults.csv: intervals of healthy.csv, of the rows drawn and of the primary claims", iv, ig, 1e-8)
    y = np.load(base.DATA / "test_set.npz")["y"]
    acc = base.image_sets(E14Config(), len(y))[2][:e.net_images]
    P = [np.load(run / "records" / f"net_{s}.npz") for s in seeds]
    ib = np.random.default_rng(ss(e.seed_base, 13)).integers(0, len(acc), (e.n_boot, len(acc)))
    exp, got = [], []
    for r in read_csv(run / "accuracy.csv"):
        ok = np.array([(p[r["fault"]] == y[acc]).mean() for p in P])
        d = sum((p["none"] == y[acc]).astype(int) - (p[r["fault"]] == y[acc]).astype(int) for p in P)
        b = np.sort(d[ib].sum(axis=1)) / (len(P) * len(acc))
        exp += [ok.mean(), ok.min(), ok.max(), d.sum() / (len(P) * len(acc)), order_quantile(b, 0.025), order_quantile(b, 0.975)]
        got += [float(r[k]) for k in ("accuracy", "accuracy_min", "accuracy_max", "loss", "loss_lo", "loss_hi")]
    exp, got = np.array(exp), np.array(got)
    line("C accuracy.csv", len(exp), int((np.abs(exp - got) > 1e-12).sum()))
    a, w = "data_line_open", "word_line_open"
    cl = [keep["none"] - 0.01, keep[(a, "renewal")] - keep[(a, "persistent")], keep[(a, "after_renewal")] - keep[(a, "in_use")],
          keep[(w, "in_use")] - 0.01, keep[(w, "renewal")] - keep["none"], keep[("adc_5_1", "either")] - keep[("adc_5_1", "persistent")]]
    res = [(v[0],) + bca(*cut(v)) for v in cl]
    ps = np.array([r[3] for r in res])
    adj, top = np.zeros(len(ps)), 0.0
    for i, j in enumerate(np.argsort(ps, kind="stable")):
        top = max(top, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = top
    rows = read_csv(run / "primary.csv")
    same("C primary.csv: estimates, intervals, p, Holm", [list(r) + [x] for r, x in zip(res, adj)],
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
    kinds = ((plan_file.E142Config, "e14_2"), (plan151.E151Config, "e15_1"), (plan15.E15Config, "e15"), (E141Config, "e14_1"), (E14Config, "e14"))
    e142, e151, e, e141, e14 = (cls(**{x: as_tuple(v) for x, v in P[k].items()}) for cls, k in kinds)
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    line("A plan: faults, rules, comparisons, network faults, limits equal the plan file", None, int(not (
        P["faults"] == j(FAULTS) and P["rules"] == j(plan_file.RULES) and P["renewal"] == j(plan_file.RENEWAL) and P["main"] == plan_file.MAIN
        and P["net_faults"] == j(plan_file.NET_FAULTS) and P["limits"] == plan_file.LIMITS)))
    if not P["smoke"]:
        line("A plan: parameters equal the plan files", None, int(any(j(dataclasses.asdict(c())) != P[k] for c, k in kinds)))
    inp = {k: v for k, v in cfg["input_sha256"].items() if not (P["smoke"] and k.endswith(".md"))}
    bad = [k for k, v in inp.items() if not same_version(REPO, k, v)]
    line("A hashed inputs of config.json equal the files or a version of them in the history", len(inp), len(bad), note=", ".join(bad))
    part = run / "partial"
    if (part / "prep.npz").exists() and not (part / "prep_fresh.npz").exists():
        (part / "prep_fresh.npz").symlink_to("prep.npz")
    dev = c15.Inputs(0, e, e14, run)
    fresh = dev if P["smoke"] else c151.Fresh(e151, e, e14, run, 8)
    nd, nb = len(dev.blocks), len(fresh.blocks)
    need = [f"dev_{b}" for b in range(nd)] + [f"block_{b}" for b in range(nb)] + [f"net_{s}" for s in e142.net_seeds]
    line("A records of every job present", len(need), sum(not (run / "records" / f"{n}.npz").exists() for n in need))
    model, g_ref = MODELS[e14.model], E9Config().g_ref
    n = bad = 0
    for b in range(0, nd, 5):
        ref, W = np.load(run / "records" / f"dev_{b}.npz")["compare"], dev.weights(b)
        for d in range(len(ref)):
            X = dev.of("Xl", b, d)
            A = Chip(W, X[:e.n_learn], model, e, ss(e142.seed_base, 2, b, d), g_ref)
            for ti, t in enumerate(t for t in e142.t if t > 1):
                k0, _ = A.renew(t / 2, X[:e.n_learn], X[e.n_learn:], A.gen[0])
                k1, _ = A.renew(t, X[:e.n_learn], X[e.n_learn:], A.gen[0])
                x = np.array(compare(k1, k0, W))
                n, bad = n + x.size, bad + int((np.abs(x - ref[d, ti]) > 1e-8 * np.abs(x)).sum())
    line("B development arrays, every fifth block: comparisons of the renewals", n, bad)
    L = {(r["spread"], r["offset"]): (float(r["running_sum"]), float(r["sum_of_squares"])) for r in read_csv(REPO / plan_file.LIMITS) if r["read"] == "state"}
    for b, d in ([(0, 0), (nb - 1, 1)] if P["smoke"] else [(5, 2), (33, 0), (nb - 2, 3)]):
        rebuild(b, d, fresh, run, L, e, e151, e142, model, g_ref, np.ones(len(FAULTS), bool))
    net = base.Net()
    cal, _, acc = base.image_sets(e14, len(net.y))
    top = {n_: [] for n_ in net.names}
    for i in range(0, len(cal), 100):
        net.run(net.images(cal[i:i + 100]), net.digital, lambda n_, v: top[n_].append((np.abs(v) if n_ == "conv1" else v).ravel().copy()))
    aq = {n_: float(np.quantile(np.concatenate(v), e14.act_quantile, method="higher")) for n_, v in top.items()}
    top.clear()
    T = Tiles(net, aq, 0, e141, e14, cal[:e141.n_range_img])
    rec, x = np.load(run / "records" / "net_0.npz"), net.images(acc[:100])
    where = {n_: base.tile_sites(*net.matrix(n_).shape, 0, li, e14) for li, n_ in enumerate(net.names)}
    for f in plan_file.NET_FAULTS:
        p = net.run(x, T.conv_with(f, {} if f == "none" else where)).argmax(axis=1)
        agree(f"B network, one fault in every tile, seed 0: {f}, first 100 images", p, rec[f][:100])
    log = (REPO / "logs" / "E14.2" / f"E14.2_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    line("A run log: R2 reports equality", 1, 1 - log.count("every record equal: True"))
    if not P["smoke"]:
        line("A run log: R0, the windows at t0 equal E15.1's records", 1, int(" window values, 0 differ" not in log))
    tables(run, e142, nd, nb, e142.net_seeds, log)
    base.LINES.append(f"R3 independent check: {'PASS' if not base.FAIL else 'FAIL'}")
    print(base.LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E14.2 run {cfg['runstamp']}\n" + "\n".join(base.LINES) + "\n", encoding="utf-8")
    return 0 if not base.FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
