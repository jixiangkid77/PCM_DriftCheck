#!/usr/bin/env python3
"""Independent check of an E17.2 run, written from experiments/E17.2/E17_2_protocol.md and the plan; the experiment code is
not used. Network, chips and arrays are those of the check of E17; the variance law is integrated here from the device
formulas.

  A  hashed inputs of the run
  B  one new chip at one age: predictions and tile inputs of the first images
  C  window statistics, mean squares and widths of the law of two tiles on one new chip each, every age and fault, and the
     widths of the law on one chip of E17
  D  every table from the records, with intervals and the primary claims

    python experiments/E17.2/independent/e172_check.py --run results/E17.2/<runstamp> [--e17 results/E17/<runstamp>]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import GMIN, M, close, differ, draws, line, quant, ss, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

s_prog, CENTRE = c17.s_prog, ("none", "p1")
TOL = 1e-4                     # two numerical integrations of the law: here over the stored values themselves, there over a table


# ---- the law ----
def pair_moments(v, t, n=801):
    """Mean and variance of the difference of the two devices that store v, read at the age t (midpoint rule over programming and
    drift; the read noise enters by its variance)."""
    x = np.linspace(-8.0, 8.0, n)
    w = np.exp(-x * x / 2)
    w /= w.sum()
    mean, var = 0.0, 0.0
    for sign in (1, -1):
        g = GMIN + (1 - GMIN) * np.maximum(sign * v, 0)
        u, back = np.unique(g, return_inverse=True)
        m1, m2 = np.empty(len(u)), np.empty(len(u))
        for i in range(0, len(u), 2000):
            h = u[i:i + 2000, None]
            gp, nu = np.maximum(h + s_prog(h) * x, 0), c17.drift_exponent(h, x[None])
            f = math.log((200.0 * t + 512e-9) / 1024e-9)
            m1[i:i + 2000] = (gp @ w) * (t ** -nu @ w)
            m2[i:i + 2000] = ((gp ** 2 * (1 + f * np.nan_to_num(c17.q_noise(gp)) ** 2)) @ w) * (t ** (-2 * nu) @ w)
        back = back.reshape(np.shape(v))
        mean, var = mean + sign * m1[back], var + (m2 - m1 ** 2)[back]
    return mean, var


class Law:
    def __init__(self, V, A, T, draws_, seq):
        self.A, self.T, self.K = A, T, V.shape[1] // M
        U = np.clip(V.reshape(len(V), self.K, M).sum(axis=2) / M, -1, 1)
        full, self.mu, self.va = np.concatenate([V, U], axis=1), [], []
        for t in T:
            m, v = pair_moments(full, t)
            C = V.shape[1]
            self.mu.append(m[:, C:] - m[:, :C].reshape(len(V), self.K, M).mean(axis=2))
            self.va.append(v[:, C:] + v[:, :C].reshape(len(V), self.K, M).sum(axis=2) / M ** 2)
        self.move = np.zeros((len(T), draws_))
        for d in range(draws_):
            r1, r2 = [np.random.default_rng(x) for x in np.random.SeedSequence([*seq, d]).spawn(2)]
            z = r1.standard_normal((4,) + full.shape)
            B = c17.Tile.__new__(c17.Tile)
            B.gp, B.gn = np.maximum(A.tp + s_prog(A.tp) * z[0], 0), np.maximum(A.tn + s_prog(A.tn) * z[1], 0)
            B.np, B.nn = c17.drift_exponent(A.tp, z[2]), c17.drift_exponent(A.tn, z[3])

            def res(t):
                P, N = B.state(t, r2.standard_normal((2,) + full.shape))
                y = A.p @ (P - N)
                return y[A.C:] - y[:A.C].reshape(self.K, M).mean(axis=1)
            for i, t in enumerate(T):
                self.move[i, d] = np.mean((res(t) - res(max(t / 2, 1.0))) ** 2)

    def var(self, X, i, probe):
        a = X.sum(axis=1) / self.A.p.sum()
        Z = X - np.outer(a, self.A.p) * probe
        G, a2 = Z.T @ Z / len(Z), probe * np.mean(a ** 2)
        inner = np.mean([self.mu[i][:, k] @ G @ self.mu[i][:, k] + np.diag(G) @ self.va[i][:, k] for k in range(self.K)])
        return inner + a2 * self.move[i].mean() + (1 + a2) * self.A.q ** 2 / 8 / 12

    def widths(self, stores):
        """centre x (inputs of t0, of the last renewal) x age: width over that at t0."""
        out = np.empty((2, 2, len(stores)))
        for o in (0, 1):
            v0 = self.var(stores[0], 0, o)
            out[o] = [[math.sqrt(self.var(stores[0], i, o) / v0) for i in range(len(stores))], [math.sqrt(self.var(X, i, o) / v0) for i, X in enumerate(stores)]]
        return out


def shrink(ms):
    return np.sqrt((ms + ms.mean(axis=-1, keepdims=True)) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e, smoke = cfg["plan"], cfg["plan"]["e17_2"], cfg["plan"]["smoke"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    e17, nl, seed, s17, T, B = p17["e17"], p17["e15"]["n_learn"], e["seed_base"], p17["e17"]["seed_base"], e["t"], e["n_boot"]
    plan, n_store, n_use = ((2, 1000), 50, 100) if smoke else (p17["e15"]["eval_runs"], e17["n_store"], e17["n_use"])
    rules, faults, i17 = [tuple(r) for r in P["rules"]], P["faults"], [e17["t"].index(t) for t in T]
    arms, names17 = [tuple(x) for x in p17["arms"]], [r[0] for r in p17["rules"]]
    timed, u17 = [x[0] for x in arms].index("timed"), {"none": names17.index("none_shrunk"), "p1": names17.index("p1_shrunk")}
    if not smoke:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu = J["blocks"]["dev"], J["blocks"]["use"]
    # B
    net, chips = c17.Net(), range(e["first_chip"], e["first_chip"] + e["chips"])
    order, a = ss(20261236, 1).permutation(len(net.y)), e17["first_image"]
    cal, use, hw = order[:500], order[a + n_store:a + n_store + n_use], {}
    R, seq, i, c = c17.Ranges(net, cal, n_store), (s17, 9, 1, chips[0]), max(len(T) - 2, 0) if len(T) > 2 else len(T) - 1, chips[0]
    gain, G = c17.gain_of(R, c17.chip_state(net, seq, max(T[i] / 2, 1.0), 1 + 2 * i)), c17.chip_state(net, seq, T[i], 2 + 2 * i)
    rec = np.load(run / "partial" / f"chip_{c}.npz")
    net.run(net.x(use[:1]), net.plain(lambda n, v: hw.setdefault(n, net.cols(n, v)[1:])))
    pos = [(ss(seed, 7, c, b).integers(0, n_use * hw[x[0]][0] * hw[x[0]][1] - plan[1] + 1, (plan[0], 1)) + np.arange(plan[1])).ravel() for b, x in enumerate(bu)]
    cnt = {s: [0, 0] for s in c17.STAGES}

    def tap(n, inp):
        for b in [b for b in range(len(bu)) if bu[b][0] == n]:
            u, h, w = net.cols(n, inp)
            sel = np.nonzero(pos[b] < len(inp) * h * w)[0]
            mine = np.rint(np.clip(u[pos[b][sel], bu[b][1]:bu[b][1] + 128] / R.a[n], 0, 1) * 255)
            k = cnt[n.split(".")[0]]
            k[0], k[1] = k[0] + int((mine != rec[f"use_{i}_{b}"][sel]).sum()), k[1] + mine.size
    pred = net.run(net.x(use[:100]), c17.analog(net, R, G, gain, tap)).argmax(axis=1)
    line(f"B chip {c}, t/t0 {T[i]:g}: predictions of the first images", 100, 0 if (pred != rec[f"pred_{i}"][:100]).sum() <= 1 else 1)
    for s, allow in zip(c17.STAGES, (1e-3, 1e-2, 5e-2, 0.2)):
        line(f"B chip {c}, t/t0 {T[i]:g}: tile inputs of {s} at the positions in these images", cnt[s][1], 0 if cnt[s][0] <= allow * cnt[s][1] else cnt[s][0],
             f"[{cnt[s][0]} changed by rounding, {cnt[s][0] / max(cnt[s][1], 1):.1e}]")
    # C
    des = np.load(r17 / "partial" / "design.npz")
    for b, c in ((len(bu) // 3, chips[-1]), (len(bu) - 1, chips[0])):
        ln, r0, c0, cb = bu[b]
        V, Z, U = net.V[ln][r0:r0 + 128, c0:c0 + cb], np.load(run / "records" / f"tile_{b}.npz"), np.load(run / "partial" / f"chip_{c}.npz")
        A = c17.Tile(V, des[f"use{b}"] / 255.0, (s17, 1, 1, b, c))
        law, fp, d, first = Law(V, A, T, e["law_draws"], (seed, 5, b)), c17.site(s17, b, c, A.R, A.K), c - chips[0], None
        stores, n, ms = [U[f"store_{i}_{b}"] / 255.0 for i in range(len(T))], [0, 0, 0, 0], []
        close(f"C tile {b}, chip {c}: widths of the law", law.widths(stores), Z["rho"][..., d], TOL)
        for i, t in enumerate(T):
            rng, X = ss(s17, 2, 1, b, c, i17[i]), U[f"use_{i}_{b}"] / 255.0
            k = A.renew(max(t / 2, 1.0), stores[i][:nl], stores[i][nl:], e["corr"], rng)
            ms.append([k["ms"][o] for o in CENTRE])
            first = first or {o: shrink(k["ms"][o]) for o in CENTRE}
            S = A.state(t, rng.standard_normal((2,) + A.gp.shape))
            cd, ck = A.codes(X, S)
            x_c, x_s = A.parts(cd, ck)
            for oi, o in enumerate(CENTRE):
                mine = c17.three(A.z(o, X, x_c, x_s, k, slice(None)) / first[o])
                n[0], n[1] = n[0] + mine.size, n[1] + differ(mine, Z["healthy"][oi, i, d])
            at = np.arange(plan[0] * plan[1] // 100) * 100
            for fi, f in enumerate(faults):
                Xf, cf, sf = A.fault(X, S, f, fp, cd, ck, at)
                for oi, o in enumerate(CENTRE):
                    mine = c17.three(A.z(o, Xf, cf, sf, k, slice(fp["g"], fp["g"] + 1)) / first[o][fp["g"]])[:, 0]
                    n[2], n[3] = n[2] + mine.size, n[3] + differ(mine, Z["faulty"][oi, i, d, :, fi])
        line(f"C tile {b}, chip {c}: healthy windows, both centres, every age", n[0], n[1])
        line(f"C tile {b}, chip {c}: group with a fault, both centres, every age and fault", n[2], n[3])
        close(f"C tile {b}, chip {c}: mean squares of the test inferences", np.moveaxis(np.array(ms), 0, 1), Z["ms"][:, :, d], 1e-8)
        Q = np.load(r17 / "partial" / "use_1.npz")
        for ai, (arm, src, _) in enumerate(arms):
            close(f"C tile {b}, chip 1 of E17, arm {arm}: widths of the law", law.widths([Q[f"store_{'ideal' if src == 'ideal' else k}_{b}"] / 255.0 for k in i17]),
                  np.load(run / "records" / f"law_{b}.npz")["rho17"][ai][..., 1], TOL)
    # D
    sd, su, layer = [x[0].split(".")[0] for x in bd], [x[0].split(".")[0] for x in bu], [x[0] for x in bu]
    stages = [s for s in c17.STAGES if s in su]
    Wd, Wu = draws(sd, B, seed, 11, 0), draws(su, B, seed, 11, 1)
    cals = [np.load(r17 / "records" / f"cal_{b}.npz")["cal"] for b in range(len(bd))]
    old17 = [np.load(r17 / "records" / f"ev_{b}.npz") for b in range(len(bu))]
    H17, ms17 = [{o: r["healthy"][:, u17[o]][:, i17].astype(float) for o in CENTRE} for r in old17], [r["ms"][:, i17].astype(float) for r in old17]
    new, rho17 = [dict(np.load(run / "records" / f"tile_{b}.npz")) for b in range(len(bu))], [np.load(run / "records" / f"law_{b}.npz")["rho17"] for b in range(len(bu))]
    tw, sw = np.array([J["tiles"][x] / layer.count(x) for x in layer]), np.array([J["checks"][s] for s in stages], float)
    sw, of = sw / sw.sum(), {s: [b for b in range(len(bu)) if su[b] == s] for s in stages}
    ends = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    per_stage = lambda h: np.stack([(Wu * h)[:, of[s]].sum(axis=1) / Wu[:, of[s]].sum(axis=1) for s in stages], axis=1)  # noqa: E731
    six = c17.OFFS.index("none"), c17.OFFS.index("p1")
    lim = {}

    def limits(ai, o):
        if (ai, o) not in lim:
            L = np.empty((B + 1, len(bu), 2))
            for s in stages:
                ids = [b for b in range(len(bd)) if sd[b] == s]
                for j in (0, 1):
                    v = np.concatenate([cals[b][ai, u17[o], ..., j].ravel() for b in ids])
                    own = np.concatenate([np.full(cals[b][ai, u17[o], ..., j].size, b) for b in ids])
                    k = np.argsort(v, kind="stable")
                    v, own = v[k], own[k]
                    for r in range(B + 1):
                        cum = np.cumsum(Wd[r][own])
                        L[r, of[s], j] = v[np.argmax(cum >= (1 - e17["alpha_pair"]) * cum[-1] - 1e-9)]
            lim[ai, o] = L.astype(np.float32)
        return lim[ai, o]

    def wide(w, ms, rho):
        """Width in use over that at t0: ages x chips x groups; ms and rho of one centre."""
        if w == "measured":
            return shrink(ms) / shrink(ms)[:1]
        return np.ones_like(ms) * (1.0 if w == "t0" else rho[("law_in0", "law").index(w)][..., None])

    def windows(o, w, b, i, ai=None):
        """Statistics of the healthy windows over the width in use: chips x windows x groups x 2."""
        oi = CENTRE.index(o)
        if ai is None:
            x, k = new[b]["healthy"][oi, i].astype(float), wide(w, new[b]["ms"][oi], new[b]["rho"][oi])[i]
        else:                                                        # records of E17: over the width measured at that age
            m = ms17[b][ai][:, :, six[oi]]
            x, k = H17[b][o][ai, i], (wide(w, m, rho17[b][ai][oi]) / wide("measured", m, None))[i]
        k = k[:, None, :]
        return np.stack([x[..., 0] / k, x[..., 1] / k ** 2], axis=-1).astype(np.float32)

    def above(x, L):
        x = x.reshape(-1, 2)
        one, back = np.unique(L, axis=0, return_inverse=True)
        return np.array([((x[:, 0] > q[0]) | (x[:, 1] > q[1])).mean() for q in one])[back.ravel()]

    # a value at a limit may fall on either side after the change of units; the share then moves by one window
    rate, mine, old = {}, [], []
    for x in table(run / "rates.csv"):
        off, w = {r[0]: r[1:] for r in rules}[x["rule"]]
        ai, i, key = [y[0] for y in arms].index(x["arm"]), T.index(float(x["t_rel"])), (x["chips"], x["arm"], x["rule"], x["t_rel"])
        if key not in rate:
            L = limits(ai, off)
            st = per_stage(np.stack([above(windows(off, w, b, i, None if x["chips"] == "new" else ai), L[:, b]) for b in range(len(bu))], axis=1))
            rate[key] = {**{s: st[:, j] for j, s in enumerate(stages)}, "network": st @ sw}
        mine, old = mine + ends(rate[key][x["part"]]), old + [float(x[k]) for k in ("windows_reported", "lo", "hi")]
    close("D rates.csv with its intervals", mine, old, 2e-6)
    seen, factor = {}, {}
    level = lambda x, q: np.maximum(x[..., 0] / q[0], np.sqrt(x[..., 1] / q[1]))  # noqa: E731
    for name, off, w in rules:
        L, oi = limits(timed, off), CENTRE.index(off)
        for i in range(len(T)):
            for s in stages:
                v = [level(windows(off, w, b, i), L[0, b]).ravel() for b in of[s]]
                own = np.concatenate([np.full(x.size, b) for x, b in zip(v, of[s])])
                v = np.concatenate(v)
                k = np.argsort(v, kind="stable")
                v, own = v[k], own[k]
                factor[s] = np.array([v[np.argmax(np.cumsum(z) >= (1 - e["alpha_window"]) * z.sum() - 1e-9)] for z in (Wu[r][own] for r in range(B + 1))])
            for fi, f in enumerate(faults):
                h, m = np.empty((B + 1, len(bu))), np.empty((B + 1, len(bu)))
                for b in range(len(bu)):
                    z, g = new[b], new[b]["group"]
                    k = wide(w, z["ms"][oi], z["rho"][oi])[i][np.arange(len(g)), g][:, None]
                    y = z["faulty"][oi, i, :, :, fi].astype(float)
                    y = np.stack([y[..., 0] / k, y[..., 1] / k ** 2], axis=-1).astype(np.float32)
                    h[:, b], q = above(y, L[:, b]), np.sort(level(y, L[0, b]).ravel())
                    m[:, b] = 1 - np.searchsorted(q, factor[su[b]], side="right") / q.size
                for how, v in (("t0", h), ("matched", m)):
                    seen[name, how, i, f] = (v * Wu * tw).sum(axis=1) / (Wu * tw).sum(axis=1)
            for how in ("t0", "matched"):
                seen[name, how, i, "nine"] = np.mean([seen[name, how, i, f] for f in faults if f == "data_line_open" or f.startswith("adc")], axis=0)
    mine, old = [], []
    for x in table(run / "detection.csv"):
        for how, cols in (("t0", ("tiles", "lo", "hi")), ("matched", ("matched_tiles", "matched_lo", "matched_hi"))):
            mine, old = mine + ends(seen[x["rule"], how, T.index(float(x["t_rel"])), x["fault"]]), old + [float(x[k]) for k in cols]
    close("D detection.csv with its intervals", mine, old, 2e-4, 2e-3)
    mine, old = [], []
    for x in table(run / "nine.csv"):
        mine, old = mine + ends(seen[x["rule"], x["limits"], T.index(float(x["t_rel"])), "nine"]), old + [float(x[k]) for k in ("nine_tiles", "lo", "hi")]
    close("D nine.csv with its intervals", mine, old, 2e-4)
    mine, old, over = [], [], None
    for x in table(run / "spread.csv"):
        oi, i, ai = int(x["centre"] == "probe"), T.index(float(x["t_rel"])), [y[0] for y in arms].index(x["arm"])
        m = np.array([np.sqrt(z.mean(axis=-1)) for z in ([r["ms"][oi] for r in new] if x["chips"] == "new" else [r[ai][:, :, six[oi]] for r in ms17])])
        r = np.array([z["rho"][oi] for z in new] if x["chips"] == "new" else [z[ai][oi] for z in rho17])
        grown = m[:, i] / m[:, 0]
        mine, old = mine + [grown.mean()], old + [float(x["measured_over_t0"])]
        for j, k in enumerate(("law_in0", "law")):
            v = (Wu * (grown / r[:, j, i]).mean(axis=1)).sum(axis=1) / Wu.sum(axis=1)
            mine, old = mine + [r[:, j, i].mean()] + ends(v), old + [float(x[y]) for y in (f"{k}_over_t0", f"measured_over_{k}", f"{k}_lo", f"{k}_hi")]
            if (x["chips"], oi, k, T[i]) == ("new", 1, "law", e["t_primary"]):
                over = v
    close("D spread.csv with its intervals", mine, old, 1e-8)
    y, mine, old = net.y[use], [], []
    for x in table(run / "accuracy.csv"):
        ok = [float((np.load(run / "partial" / f"chip_{c}.npz")[f"pred_{T.index(float(x['t_rel']))}"] == y).mean()) for c in chips]
        mine, old = mine + [np.mean(ok), min(ok), max(ok)], old + [float(x[k]) for k in ("accuracy", "lowest_chip", "highest_chip")]
    close("D accuracy.csv", mine, old)
    ip, tp = T.index(e["t_primary"]), str(e["t_primary"])
    W, N = lambda r: rate["new", "timed", r, tp]["network"], lambda r: seen[r, "matched", ip, "nine"]
    est = {"P1": W("probe_law") - 0.01, "P2": W("probe_law_in0") - W("probe_law"), "P3": over - 1, "P4": N("probe_law") - N("zero_law"), "P5": N("probe_measured") - N("probe_law")}
    p_ = {k: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k, v in est.items()}
    holm, m = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        m = max(m, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = m
    prim = table(run / "primary.csv")
    close("D primary.csv: estimates and intervals", [ends(est[x["id"]]) for x in prim], [[float(x[c]) for c in ("estimate", "lo", "hi")] for x in prim], 2e-4)
    close("D primary.csv: p values", [[p_[x["id"]], holm[x["id"]]] for x in prim], [[float(x[c]) for c in ("p_at_most", "p_holm")] for x in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
