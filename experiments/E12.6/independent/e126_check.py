#!/usr/bin/env python3
"""Independent check of an E12.6 run, written from experiments/E12.6/E12_6_protocol.md and the plan; the experiment code is
not used. Arrays and renewals are those of the checks of E17 and E12.3, with noise in the conversions and an own model of
the faults.

  A  hashed inputs of the run
  B  window statistics and probe changes of two development arrays, limits from the development records
  C  two arrays: counts without a fault, faults that stay and errors that end under every policy, noise and age
  D  every table from the records, with intervals and the primary claims

    python experiments/E12.6/independent/e126_check.py --run results/E12.6/<runstamp> [--e17 results/E17/<runstamp>]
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
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / n / "independent") for n in ("E17", "E12.3", "E12.4")]
import e17_check as c17  # noqa: E402
from e17_check import M, adc, close, draws, line, ss, table  # noqa: E402
from e123_check import World  # noqa: E402
from e124_check import groups, moved, reports  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

OF = {"p1_shrunk": "p1", "rows_shrunk": "rows", "dig_p1_shrunk": "dig_p1"}


class Noisy(c17.Tile):
    """E17's tile of the check, every conversion with noise; the noise belongs to the batch of inputs."""
    sigma, key = 0.0, None

    def rough(self, X):
        if not self.sigma:
            return 0.0
        return self.sigma * self.q * ss(*self.key, len(X), int(np.rint(X.sum() * 255))).standard_normal((len(X), self.C + self.K))

    def codes(self, X, S):
        y = X @ (S[0] - S[1]) + self.rough(X)
        return adc(y[:, :self.C], self.q, 8), adc(y[:, self.C:], self.q / 4, 10)

    def with_fault(self, X, S, f, fp, n):
        """Codes of all columns with the fault f; n: noise of the conversions in volts."""
        P, N, j = S[0].copy(), S[1].copy(), fp["g"] * M + fp["j1"]
        c = self.C + fp["g"]
        line_ = {"data_line_open": (j, 0), "data_line_half": (j, 64), "checksum_line_open": (c, 0)}.get(f)
        if line_:
            (P if fp["pol"] == 0 else N)[line_[1]:, line_[0]] = 0
        for i, a in {"data_group8_stuck": [(i, fp["g"] * M + b) for i, b in zip(fp["i8"], fp["j8"])], "checksum_device_stuck": [(fp["i1"], c)]}.get(f, []):
            P[i, a] = 1.0 if self.tp[i, a] < (1 + c17.GMIN) / 2 else c17.GMIN
        y = X @ (P - N)
        if f == "data_short":
            b = fp["g"] * M + fp["near"]
            y[:, j] = y[:, b] = (y[:, j] + y[:, b]) / 2
        if f == "offset_8":
            y[:, j] += 8 * self.q
        y = y + n
        cd, ck = adc(y[:, :self.C], self.q, 8), adc(y[:, self.C:], self.q / 4, 10)
        cd[:, j] = broken(cd[:, j], f) if f != "offset_8" else cd[:, j]
        return cd, ck


def broken(u, f):
    """Codes u of a data converter with the fault f."""
    u = np.asarray(u).astype(int)
    if f[:3] == "adc":
        return c17.set_bit(u, int(f[4]), int(f[6]))
    if f[:4] == "flip":
        w = 2 ** int(f[5])
        v = np.where((u % 256 // w) % 2 == 1, u % 256 - w, u % 256 + w)
        return np.where(v > 127, v - 256, v)
    return {"data_dead": 0 * u, "offset_8": np.minimum(u + 8, 127)}.get(f, u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e12_6"]
    res = REPO / "results"
    r17, r123, r124, r125 = Path(a_.e17).resolve() if a_.e17 else res / "E17" / P["e17_run"], res / "E12.3" / P["e12_3_run"], res / "E12.4" / P["e12_4_run"], res / "E12.5" / P["e12_5_run"]
    p17, p123, p125 = (json.loads((r / "config.json").read_text(encoding="utf-8"))["plan"] for r in (r17, r123, r125))
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    seed, s17, T, T17, nl, pol, noise = e["seed_base"], p17["e17"]["seed_base"], e["t"], p17["e17"]["t"], p17["e15"]["n_learn"], P["policies"], P["noise"]
    s3, s5, t3 = (20261249, 20261249, [1.0, 1e4]) if P["smoke"] else (p123["e12_3"]["seed_base"], p125["e12_5"]["seed_base"], p123["e12_3"]["t"])
    corr = {a[0]: a[2] for a in p17["arms"]}[p17["main"][0]]
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu = J["blocks"]["dev"], J["blocks"]["use"]
    sd, su = [b[0].split(".")[0] for b in bd], [b[0].split(".")[0] for b in bu]
    stages = [s for s in c17.STAGES if s in su]
    N, nv, delay = p17["e15"]["eval_runs"][0] * p17["e15"]["eval_runs"][1], e["n_verify"], e["delay"]
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    shape = lambda A: (2,) + A.gp.shape  # noqa: E731
    spread = lambda v: np.sqrt((v + v.mean()) / 2)  # noqa: E731
    rules = list(OF)
    # B
    for b, d in ((0, 1), (len(bd) - 1, p17["e17"]["dev_chips"] - 1)):
        old, U = np.load(run / "records" / f"dev_{b}.npz"), np.load(r17 / "partial" / f"dev_{d}.npz")
        Xs, X, v, w = U[f"store_0_{b}"] / 255.0, U[f"use_0_{b}"] / 255.0, [], []
        for si, sg in enumerate(noise):
            W = World(net, des, bd, "dev", b, d, s17)
            A = W.A
            A.__class__, A.sigma, A.key, rng = Noisy, sg, (seed, 8, b, d, 0), ss(s17, 2, 0, b, d, 0)
            k = W.renew(1.0, Xs[:nl], Xs[nl:], rng, corr)
            part = A.parts(*A.codes(X, A.state(1.0, rng.standard_normal(shape(A)))))
            v += [np.abs(c17.three(A.z(OF[r], X, *part, k, slice(None)) / spread(k["ms"][OF[r]])) - old["cal"][si, j, d]).max() for j, r in enumerate(rules)]
            for i, t in enumerate(T):
                A.key, rng, n = (seed, 8, b, d, 1 + i), ss(seed, 2, b, d, i), ss(seed, 9, b, d, i).standard_normal((e["dev_states"], A.C + A.K))
                k = W.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], rng, corr)
                for q in range(e["dev_states"]):
                    S = A.state(t, rng.standard_normal(shape(A)))
                    c = adc((A.p[None] @ (S[0] - S[1]) + sg * A.q * n[q:q + 1])[:, :A.C], A.q, 8)
                    w.append(np.abs(moved(W, c[0], k) - old["far"][si, i, d, q]).max())
        line(f"B development tile {b}, chip {d}: window statistics of the rules, changes of the probe", len(v) + len(w), int(sum(x > 2e-3 for x in v) + sum(x > 1e-9 for x in w)))
    dev = [np.load(run / "records" / f"dev_{b}.npz") for b in range(len(bd))]
    top = lambda v, a: float(np.sort(v, axis=None)[math.ceil(round((1 - a) * v.size, 7)) - 1])  # noqa: E731
    lim, far, mine, old = {}, {}, [], []
    for r in table(run / "limits.csv"):
        s, si = r["stage"], noise.index(float(r["noise"]))
        ids = [b for b in range(len(bd)) if sd[b] == s]
        for j, q in enumerate(rules):
            v = np.concatenate([dev[b]["cal"][si, j].reshape(-1, 3) for b in ids])
            lim[s, si, q] = [top(v[:, m], a) for m, a in enumerate((0.005, 0.005, 0.001))]
            mine, old = mine + lim[s, si, q], old + [float(r[f"{q}_{x}"]) for x in ("sum", "squares", "one")]
        for i, t in enumerate(T):
            v = np.concatenate([dev[b]["far"][si, i].ravel() for b in ids])
            for p in pol:
                if p.startswith("spread"):
                    far[s, si, i, p] = top(v, e["alpha_window"] * int(p[7:]) / 100)
                    mine, old = mine + [far[s, si, i, p]], old + [float(r[f"{p}_{t:g}"])]
    close("B limits.csv", mine, old, 1e-6)
    # C
    L17 = {r["stage"]: [float(r[c]) for c in ("running_sum", "sum_of_squares", "one_inference")] for r in table(r17 / "limits.csv")
           if (r["arm"], r["limits"], r["rule"]) == (p17["main"][0], "stage", "p1_shrunk")}
    ta, tb = ({r["stage"]: r for r in table(r / "tolerances.csv")} for r in (r123, r124))
    nb = {"counts without a fault": [0, 0], "faults that stay": [0, 0], "errors that end": [0, 0]}
    for b, d in ((0, 0), (len(bu) - 1, e["fault_chips"] - 1)):
        W, U, F = World(net, des, bu, "use", b, d, s17), np.load(r17 / "partial" / f"use_{d}.npz"), np.load(run / "records" / f"tile_{b}.npz")
        A, st, g = W.A, W.st, W.fp["g"]
        A.__class__ = Noisy
        r0, c3 = ss(s3, 4, b, d), p123["e12_3"]
        r0.integers(0, c3["period_check"], A.K), r0.integers(0, c3["period_probe"]), [r0.integers(0, w) for w in c3["bit_windows"]]
        onset, rs = int(r0.integers(0, 1000)), ss(s5, 4, b, d)
        starts = [rs.integers(0, 1000 - L + 1, 8) + 1000 * np.arange(8) for L in P["bursts"]]
        one, many, stored, move = (float(x[st][c]) for x, c in ((ta, "one"), (ta, "many"), (tb, "stored"), (tb, "move")))
        plan = {}
        for p in pol:
            if p[:5] in ("tests", "sprea"):
                q = int(p.split("_")[1])
                step, rq = (q, ss(s5, 5, b, d, q)) if p[0] == "t" else (q // 3, ss(seed, 5, b, d, q))
                plan[p] = list(range(int(rq.integers(step)), N, step))
        for si, i in np.ndindex(len(noise), len(T)):
            t, i17 = T[i], T17.index(T[i])
            A.sigma, A.key, rng = noise[si], (seed, 6, b, d, i), ss(s3, 3, b, d, t3.index(t) if t in t3 else len(t3))
            Xs, X = U[f"store_{i17}_{b}"] / 255.0, U[f"use_{i17}_{b}"] / 255.0
            k = W.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], rng, corr)
            S = A.state(t, rng.standard_normal(shape(A)))
            shots = {p: noise[si] * ss(seed, 7, b, d, i, j).standard_normal((len(v), 3, A.C + A.K)) for j, (p, v) in enumerate(plan.items())}

            def see(f):
                get = (lambda X_, n: A.with_fault(X_, S, f, W.fp, n)) if f else (lambda X_, n: Noisy.with_fault(A, X_, S, "", W.fp, n))
                cd, ck = get(X, A.rough(X))
                part = A.parts(cd, ck)
                z = {r: A.z(o, X, *part, k, slice(None)) / spread(k["ms"][o]) for r, o in OF.items()}
                Xt = Xs[nl:]
                r2 = np.sqrt((W.err(Xt, *get(Xt, A.rough(Xt)), k["kap"]) ** 2).mean(axis=0)) / k["e"]
                tell = {}
                for p, v in plan.items():
                    c = get(np.repeat(A.p[None], len(v), axis=0), A.q * shots[p][:, 0])[0]
                    y0 = k["y"]
                    y = c.astype(float)
                    dy = np.abs(y - np.outer(y @ y0 / (y0 @ y0), y0)) / np.abs(y0).mean()
                    kinds = [dy.reshape(len(v), A.K, M).max(axis=2) > (move if p[0] == "t" else far[st, si, i, p])]
                    for m, ref in enumerate(P["references"]):
                        u = np.clip(np.rint(ref + shots[p][:, 1 + m, :A.C]), -128, 127)
                        if f:
                            u[:, g * M + W.fp["j1"]] = broken(u[:, g * M + W.fp["j1"]], f)
                        kinds.append((np.abs(u - ref) > 4).reshape(len(v), A.K, M).any(axis=2))
                    tell[p] = kinds[0] | kinds[1] | kinds[2] if p[0] == "t" else np.array([kinds[q % 3][q] for q in range(len(v))])
                return z, W.err(X, cd, ck, k["kap"]) ** 2, np.array([r2[c].max() > stored for c in groups(A)]), tell

            def play(v, h, gg, on):
                """Per policy (inference, first check fails, its length, second checks fail)."""
                cols, out = groups(A)[gg], []
                E, er = np.where(on[:, None], v[1][:, cols], h[1][:, cols]), k["e"][cols]

                def after(j):
                    j = min(j + 1, N - nv)
                    return bool((np.sqrt(E[j:j + nv].mean(axis=0)) > many * er).any())

                def add(sums, single):
                    r = [(j, after(j), nv) for j in sums] + [(int(j), bool((np.sqrt(E[j]) > one * er).any()), 0) for j in single]
                    out.append([(j, y, w, bool(y and v[2][gg] and j + delay + nv < N and after(j + delay))) for j, y, w in r])
                z = {r: np.where(on, v[0][r][:, gg], h[0][r][:, gg]) for r in OF}
                add(reports(z["p1_shrunk"], L17[st]), [])
                for r, l_ in (("p1_shrunk", L17[st]), *((r, lim[st, si, r]) for r in rules)):
                    add(reports(z[r], l_), np.nonzero(np.abs(z[r]) > l_[2])[0])
                for p, at in plan.items():
                    add([j for q, j in enumerate(at) if (v if on[j] else h)[3][p][q, gg]], [])
                return out
            h = see(None)
            for gg in range(A.K):
                for p, r in enumerate(play(h, h, gg, np.ones(N, bool))):
                    mine = [sum(x[2] > 0 for x in r), sum(x[2] == 0 for x in r), sum(x[1] for x in r), sum(x[3] for x in r)]
                    nb["counts without a fault"][0] += 4
                    nb["counts without a fault"][1] += int((np.array(mine) != np.r_[F["reports"][si, i, d, p, gg], F["caught"][si, i, d, p, gg], F["declared"][si, i, d, p, gg]]).sum())
            for f in dict.fromkeys(P["faults"] + P["burst_faults"]):
                v = see(f)
                if f in P["faults"]:
                    for p, r in enumerate(play(v, h, g, np.arange(N) >= onset)):
                        got = [x[0] + x[2] - onset for x in r if x[0] >= onset and x[1]]
                        nb["faults that stay"][0] += 1
                        nb["faults that stay"][1] += (min(got) if got else -1) != F["t_caught"][si, i, d, P["faults"].index(f), p]
                if f in P["burst_faults"]:
                    for li, L in enumerate(P["bursts"]):
                        on = np.isin(np.arange(N), (starts[li][:, None] + np.arange(L)).ravel())
                        for p, r in enumerate(play(v, h, g, on)):
                            for q, s0 in enumerate(starts[li]):
                                nb["errors that end"][0] += 1
                                nb["errors that end"][1] += any(s0 <= x[0] < s0 + L and x[1] for x in r) != bool(F["burst"][si, i, d, P["burst_faults"].index(f), li, q, p])
    for what, (n, bad) in nb.items():
        line(f"C {what}: every policy, noise and age for two arrays", n, bad)
    # D
    B, layer = e["n_boot"], [b[0] for b in bu]
    Wt, su_ = draws(su, B, seed, 11, 0), np.array(su)
    tw, chk = np.array([J["tiles"][n] / layer.count(n) for n in layer]), {s: float(J["checks"][s]) for s in stages}
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    R = [dict(np.load(run / "records" / f"tile_{b}.npz")) for b in range(len(bu))]
    tiled = lambda v: ((Wt * tw) @ v) / (Wt * tw).sum(axis=1)  # noqa: E731
    image = lambda v: sum(chk[s] * (Wt[:, su_ == s] @ v[su_ == s]) / Wt[:, su_ == s].sum(axis=1) for s in stages)  # noqa: E731
    at = lambda r: (noise.index(float(r["noise"])), T.index(float(r["t_rel"])), pol.index(r["policy"]))  # noqa: E731
    mine, old = [], []
    for r in table(run / "cost.csv"):
        si, i, p = at(r)
        n8, n1 = (np.array([z["reports"][si, i, :, p, :, q].mean() / N for z in R]) for q in (0, 1))
        got, dec = np.array([z["caught"][si, i, :, p].mean() / N for z in R]), [z["declared"][si, i, :, p] for z in R]
        name, every = r["policy"], image(8 * n8 + n1)[0] / sum(chk.values())
        test = name[:5] in ("tests", "sprea")
        mine += [48 / int(name.split("_")[1]) if test else float(name[:3] != "dig"), (0.0 if test else 3.0 if name[:6] == "online" else 131.0) + every * 17 * 128]
        mine += three(image(n8 + n1)) + three(image(got)) + [sum(x.sum() for x in dec), sum(np.count_nonzero(x) for x in dec), sum(x.size for x in dec)]
        old += [float(v) for v in list(r.values())[3:]]
    close("D cost.csv with its intervals", mine, old, 1e-8)
    share = lambda si, i, f, p, h: tiled(np.array([np.mean([0 <= x <= h for x in z["t_caught"][si, i, :, P["faults"].index(f), p]]) for z in R]))  # noqa: E731
    burst = lambda si, i, f, L, p: tiled(np.array([z["burst"][si, i, :, P["burst_faults"].index(f), P["bursts"].index(L), :, p].mean() for z in R]))  # noqa: E731
    mine, old = [], []
    for r in table(run / "found.csv"):
        si, i, p = at(r)
        for h in e["horizon"]:
            mine, old = mine + three(share(si, i, r["fault"], p, h)), old + [float(r[f"caught_{h}{x}"]) for x in ("", "_lo", "_hi")]
    close("D found.csv with its intervals", mine, old, 1e-8)
    mine, old = [], []
    for r in table(run / "bursts.csv"):
        si, i, p = at(r)
        mine, old = mine + three(burst(si, i, r["fault"], int(r["inferences"]), p)), old + [float(r[x]) for x in ("caught", "lo", "hi")]
    close("D bursts.csv with its intervals", mine, old, 1e-8)
    i, est, prim = T.index(e["t_primary"]), {}, table(run / "primary.csv")
    for r in prim:
        w = r["claim"].replace(",", "").split()                               # fault, caught within | present for, h, inferences, a, minus, b, noise, level
        h, a, b, si = int(w[3]), pol.index(w[5]), pol.index(w[7]), noise.index(float(w[9]))
        v = (lambda p: share(si, i, w[0], p, h)) if w[1] == "caught" else (lambda p: burst(si, i, w[0], h, p))  # noqa: B023
        est[r["id"]] = v(a) - v(b)
    p_ = {q: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for q, v in est.items()}
    holm, m = {}, 0.0
    for j, q in enumerate(sorted(p_, key=lambda q: p_[q])):
        m = max(m, min(1.0, p_[q] * (len(p_) - j)))
        holm[q] = m
    close("D primary.csv: estimates, intervals, p values", [three(est[r["id"]]) + [p_[r["id"]], holm[r["id"]]] for r in prim],
          [[float(r[x]) for x in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for r in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
