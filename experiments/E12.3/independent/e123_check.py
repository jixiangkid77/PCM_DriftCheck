#!/usr/bin/env python3
"""Independent check of an E12.3 run, written from experiments/E12.3/E12_3_protocol.md and the plan; the experiment
code is not used. Arrays, faults and resampling are those of the independent check of E17.

  A  hashed inputs of the run
  B  development tolerances: one tile rebuilt, the quantiles of every stage
  C  reports, checks and times of every policy for some arrays: healthy groups, faults that stay, bursts
  D  every table from the records; the primary claims with their intervals

    python experiments/E12.3/independent/e123_check.py --run results/E12.3/<runstamp> [--e17 results/E17/<runstamp>]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import adc, close, draws, line, site, ss, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

M = 16
OF = {"online_p1": ("p1", "p1_shrunk"), "online_dig": ("dig_p1", "dig_p1_shrunk")}


class World:
    """Everything that belongs to one array at one age: the checker after a renewal and the read state in use."""

    def __init__(self, net, des, blocks, kind, b, d, seed17):
        ln, r0, c0, cb = blocks[b]
        self.st = ln.split(".")[0]
        si = 1 if kind == "use" else 0
        self.A = c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"{kind}{b}"] / 255.0, (seed17, 1, si, b, d))
        A = self.A
        self.fp = site(seed17, b, d, A.R, A.K)
        V = net.V[ln][r0:r0 + 128, c0:c0 + cb]
        self.T = np.concatenate([V * (1 - c17.GMIN), A.Ut], axis=1)

    def err(self, X, cd, ck, kap):
        return kap * np.concatenate([cd * self.A.q, ck * self.A.q / 4], axis=1) - X @ self.T

    def renew(self, t, Xl, Xt, rng, corr):
        A = self.A
        box = []

        class Tee:                                                            # keeps the two noise draws of the renewal
            def standard_normal(self, shape):
                box.append(rng.standard_normal(shape))
                return box[-1]
        k = A.renew(t, Xl, Xt, corr, Tee())
        e1, e2 = box[0], corr * box[0] + np.sqrt(1 - corr ** 2) * box[1]
        k["y"] = A.codes(A.p[None], A.state(t, e1))[0][0]
        cd, ck = A.codes(Xt, A.state(t, e2))
        s2 = (self.err(Xt, cd, ck, k["kap"]) ** 2).mean(axis=0)
        k["e"] = np.sqrt((s2 + np.r_[np.full(A.C, s2[:A.C].mean()), np.full(A.K, s2[A.C:].mean())]) / 2)
        k["ones"] = np.array([((cd.astype(int) >> b) & 1).mean(axis=0) for b in (7, 6, 5, 4)])
        return k


def frozen_bits(c, w):
    """windows x 4 bits x columns: the bit kept its value over the window."""
    c = c.astype(int)[: len(c) // w * w].reshape(-1, w, c.shape[1])
    n = np.array([((c >> b) & 1).sum(axis=1) for b in (7, 6, 5, 4)]).transpose(1, 0, 2)
    return (n == 0) | (n == w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e12_3"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    seed, s17, T, pol, faults = e["seed_base"], p17["e17"]["seed_base"], e["t"], P["policies"], P["faults"]
    corr = {a[0]: a[2] for a in p17["arms"]}[p17["main"][0]]
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu, nl = J["blocks"]["dev"], J["blocks"]["use"], p17["e15"]["n_learn"]
    sd, su = [b[0].split(".")[0] for b in bd], [b[0].split(".")[0] for b in bu]
    stages = [s for s in c17.STAGES if s in su]
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    N = p17["e15"]["eval_runs"][0] * p17["e15"]["eval_runs"][1]
    nv, delay, (w1, w2) = e["n_verify"], e["delay"], e["bit_windows"]
    # B
    b, one, many, bits = len(bd) // 2, [], [], {w1: [], w2: []}
    for d in range(p17["e17"]["dev_chips"]):
        W, U, rng = World(net, des, bd, "dev", b, d, s17), np.load(r17 / "partial" / f"dev_{d}.npz"), ss(seed, 2, b, d)
        A = W.A
        Xs, X = U[f"store_0_{b}"] / 255.0, U[f"use_0_{b}"] / 255.0
        k = W.renew(1.0, Xs[:nl], Xs[nl:], rng, corr)
        cd, ck = A.codes(X, A.state(1.0, rng.standard_normal((2,) + A.gp.shape)))
        r = W.err(X, cd, ck, k["kap"]) / k["e"]
        grp = lambda v: np.stack([np.max(v[:, np.r_[g * M:g * M + M, A.C + g]], axis=1) for g in range(A.K)], axis=1).ravel()  # noqa: E731
        one.append(grp(np.abs(r)))
        many.append(grp(np.sqrt((r ** 2).reshape(-1, nv, r.shape[1]).mean(axis=1))))
        rare = np.minimum(k["ones"], 1 - k["ones"])
        for w in (w1, w2):
            v = np.where(frozen_bits(cd, w), rare[None], -1).max(axis=1)
            bits[w].append(v.reshape(len(v), A.K, M).max(axis=2).ravel())
    old = np.load(run / "records" / f"dev_{b}.npz")
    close(f"B development tile {b}: check statistics and bit shares", np.concatenate([np.concatenate(v) for v in (one, many, bits[w1], bits[w2])]),
          np.concatenate([old["one"], old["many"], old[f"bits_{w1}"], old[f"bits_{w2}"]]), 1e-5)
    devs = [dict(np.load(run / "records" / f"dev_{i}.npz")) for i in range(len(bd))]
    tol, mine, tab = {}, [], {r["stage"]: r for r in table(run / "tolerances.csv")}
    for s in stages:
        z = {}
        for key, al in (("one", e["alpha_check"]), ("many", e["alpha_verify"]), (f"bits_{w1}", e["alpha_bits"]), (f"bits_{w2}", e["alpha_bits"])):
            v = np.sort(np.concatenate([devs[i][key] for i in range(len(bd)) if sd[i] == s]))
            z[key] = float(v[int(np.ceil((1 - al) * len(v) - 1e-9)) - 1])
        tol[s] = z
        mine += list(z.values())
    close("B tolerances.csv", mine, [float(tab[s][k]) for s in stages for k in tol[s]], 1e-6)
    # C
    lim = {(r["rule"], r["stage"]): (float(r["running_sum"]), float(r["sum_of_squares"])) for r in table(r17 / "limits.csv")
           if r["arm"] == p17["main"][0] and r["limits"] == "stage"}
    rl = {r["comparison"]: float(r["limit"]) for r in table(REPO / "results" / "E14.2" / "20261224_1521" / "renewal_limits.csv")}
    nb = {"healthy": [0, 0], "faults": [0, 0], "bursts": [0, 0]}
    for b, d in ((0, 0), (len(bu) // 2, 1), (len(bu) - 1, 0)):
        d = min(d, e["fault_chips"] - 1)
        W, U, R = World(net, des, bu, "use", b, d, s17), np.load(r17 / "partial" / f"use_{d}.npz"), np.load(run / "records" / f"tile_{b}.npz")
        A, st, g = W.A, W.st, W.fp["g"]
        r0 = ss(seed, 4, b, d)
        ph_c, ph_p, ph_b = r0.integers(0, e["period_check"], A.K), int(r0.integers(0, e["period_probe"])), [int(r0.integers(0, w)) for w in (w1, w2)]
        onset = int(r0.integers(0, 1000))
        starts = [r0.integers(0, 1000 - L + 1, 8) + 1000 * np.arange(8) for L in P["bursts"]]
        for i, t in enumerate(T):
            rng, i17 = ss(seed, 3, b, d, i), i
            Xs, X = U[f"store_{i17}_{b}"] / 255.0, U[f"use_{i17}_{b}"] / 255.0
            k = W.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], rng, corr)
            S = A.state(t, rng.standard_normal((2,) + A.gp.shape))
            sp = {p: np.sqrt((k["ms"][o].mean() + k["ms"][o]) / 2) for p, (o, _) in OF.items()}

            def signals(cd, ck, X_=X):
                c, s = A.parts(cd, ck)
                return {p: A.z(o, X_, c, s, k, slice(None)) / sp[p] for p, (o, _) in OF.items()}, W.err(X, cd, ck, k["kap"]) ** 2, cd

            def named(cd, ck):
                y, y0 = cd[0], k["y"]
                dy = y - (y @ y0) / max(y0 @ y0, 1e-12) * y0
                c, s = A.parts(cd, ck)
                far = np.abs(((c - s)[0] - k["P"]) / sp["online_p1"]) > rl["probe"]
                return far | (np.abs(dy).reshape(A.K, M).max(axis=1) / max(np.abs(y0).mean(), 1e-12) > rl["column"])

            def play(z, E2, cd, gg, nm):
                cols = np.r_[gg * M:gg * M + M, A.C + gg]
                E_, lim_ = E2[:, cols], tol[st]["many"] * k["e"][cols]

                def fails(j):
                    j = min(j + 1, N - nv)
                    return bool((np.sqrt(E_[j:j + nv].mean(axis=0)) > lim_).any())
                at = {}
                for p, (_, rn) in OF.items():
                    u, at[p] = z[p][:, gg].reshape(-1, 100), []
                    for w, x in enumerate(u):
                        h = np.nonzero((np.abs(np.cumsum(x)) > 100 * lim[rn, st][0]) | (np.cumsum(x * x) > 100 * lim[rn, st][1]))[0]
                        at[p] += [100 * w + int(h[0])] if h.size else []
                at["periodic"] = [j for j in range(int(ph_c[gg]), N, e["period_check"]) if (np.sqrt(E_[j]) > tol[st]["one"] * k["e"][cols]).any()]
                at["probe"] = list(range(ph_p, N, e["period_probe"])) if nm[gg] else []
                sel = slice(gg * M, gg * M + M)
                for ph, w in zip(ph_b, (w1, w2)):
                    ok = np.minimum(k["ones"][:, sel], 1 - k["ones"][:, sel]) > tol[st][f"bits_{w}"]
                    at[f"bits_{w}"] = [ph + (n + 1) * w - 1 for n in np.nonzero((frozen_bits(cd[ph:, sel], w) & ok).any(axis=(1, 2)))[0]]
                at["probe+bits"], at["online_p1+probe"] = sorted(at["probe"] + at[f"bits_{w2}"]), sorted(at["online_p1"] + at["probe"])
                return {p: [(j, fails(j), fails(j) and j + delay + nv < N and fails(j + delay)) for j in v] for p, v in at.items()}

            cd0, ck0 = A.codes(X, S)
            z0, E0, _ = signals(cd0, ck0)
            pc, pk = A.codes(A.p[None], S)
            nm0 = named(pc, pk)
            for gg in range(A.K):
                r = play(z0, E0, cd0, gg, nm0)
                for pi, p in enumerate(pol):
                    v = [len(r[p]), sum(x[1] for x in r[p]), sum(x[2] for x in r[p])]
                    nb["healthy"][0] += 3
                    nb["healthy"][1] += sum(x != int(R[key][i, d, pi, gg]) for x, key in zip(v, ("reports", "caught", "declared")))
            for fi, f in enumerate(faults):
                def with_fault(X_, cd_, ck_):
                    Xf, cf, _ = A.fault(X_, S, f, W.fp, cd_, ck_, None)
                    cd1, ck1 = cd_.copy(), ck_.copy()
                    ck1[:, g] = np.rint(cf[:, 0] * 4 / A.q)
                    cd1[:, g * M:g * M + M] = fault_codes(A, Xf, S, f, W.fp, cd_)
                    return cd1, ck1
                cd1, ck1 = with_fault(X, cd0, ck0)
                z1, E1, _ = signals(cd1, ck1)
                nm1 = named(*with_fault(A.p[None], pc, pk))

                def mix(on):
                    m = on[:, None]
                    return {p: np.where(m, z1[p], z0[p]) for p in z1}, np.where(m, E1, E0), np.where(m, cd1, cd0)
                r = play(*mix(np.arange(N) >= onset), g, nm1)
                for pi, p in enumerate(pol):
                    hit = [x for x in r[p] if x[0] >= onset]
                    tc = next((x[0] + nv - onset for x in hit if x[1]), -1)
                    td = next((x[0] + delay + nv - onset for x in hit if x[2]), -1)
                    nb["faults"][0] += 2
                    nb["faults"][1] += (tc != R["t_caught"][i, d, fi, pi]) + (td != R["t_declared"][i, d, fi, pi])
                if f in P["burst_faults"]:
                    for li, L in enumerate(P["bursts"]):
                        on = np.zeros(N, bool)
                        for s0 in starts[li]:
                            on[s0:s0 + L] = True
                        r = play(*mix(on), g, nm1)
                        yes = {p: [x[0] for x in v if x[1]] for p, v in r.items()}
                        yes["probe"] = [j for j in yes["probe"] if on[j]]
                        yes["probe+bits"], yes["online_p1+probe"] = yes["probe"] + yes[f"bits_{w2}"], yes["probe"] + yes["online_p1"]
                        for si, s0 in enumerate(starts[li]):
                            for pi, p in enumerate(pol):
                                nb["bursts"][0] += 1
                                nb["bursts"][1] += any(s0 <= j < s0 + L for j in yes[p]) != bool(R["burst"][i, d, P["burst_faults"].index(f), li, si, pi])
    for what, (n, bad) in nb.items():
        line(f"C {what}: every policy for three arrays", n, bad)
    # D
    B = e["n_boot"]
    Wt = draws(su, B, seed, 11, 0)
    recs = [dict(np.load(run / "records" / f"tile_{i}.npz")) for i in range(len(bu))]
    layer = [b[0] for b in bu]
    tw, chk = np.array([J["tiles"][n] / layer.count(n) for n in layer]), np.array([J["checks"][s] for s in stages], float)

    def tiled(v):
        return ((Wt * tw) @ v) / (Wt * tw).sum(axis=1)

    def per_image(key, p, i):
        v = np.array([r[key][i, :, pol.index(p)].mean() / N for r in recs])
        return sum(chk[n] * (Wt[:, ids] @ v[ids]) / Wt[:, ids].sum(axis=1) for n, s in enumerate(stages) for ids in [np.nonzero(np.array(su) == s)[0]])

    def got(f, p, h, i, key="t_caught", more=0):
        v = np.array([[0 <= x <= h + more for x in r[key][i, :, faults.index(f), pol.index(p)]] for r in recs], float).mean(axis=1)
        return tiled(v)

    def burst(f, p, L, i):
        return tiled(np.array([r["burst"][i, :, P["burst_faults"].index(f), P["bursts"].index(L), :, pol.index(p)].mean() for r in recs]))

    def three(v):
        return [v[0], *np.quantile(v[1:], [0.025, 0.975])]
    mine, old = [], []
    for r in table(run / "healthy.csv"):
        i, p = T.index(float(r["t_rel"])), r["policy"]
        for key in ("reports", "caught", "declared"):
            mine += three(per_image(key, p, i))
            old += [float(r[f"{key}_per_image{x}"]) for x in ("", "_lo", "_hi")]
        base = {"online_p1": 3, "online_p1+probe": 3, "online_dig": 131, "periodic": 2048 / e["period_check"]}.get(p, 0)
        mine += [base + per_image("reports", p, i)[0] / chk.sum() * nv * 17 * 128, np.mean([(x["declared"][i, :, pol.index(p)] > 0).mean() for x in recs])]
        old += [float(r["products_per_inference_and_group"]), float(r["healthy_groups_declared"])]
    close("D healthy.csv with its intervals", mine, old, 1e-8)
    mine, old = [], []
    for r in table(run / "found.csv"):
        i, f, p = T.index(float(r["t_rel"])), r["fault"], r["policy"]
        for h in e["horizon"]:
            mine += three(got(f, p, h, i))
            old += [float(r[f"caught_{h}{x}"]) for x in ("", "_lo", "_hi")]
        mine += three(got(f, p, e["horizon"][-1], i, "t_declared", delay))
        old += [float(r[f"declared{x}"]) for x in ("", "_lo", "_hi")]
        x = np.array([[v if v >= 0 else np.inf for v in q["t_caught"][i, :, faults.index(f), pol.index(p)]] for q in recs])
        o, wt = np.argsort(x.ravel()), np.repeat(tw, x.shape[1])
        med = x.ravel()[o][np.nonzero(np.cumsum(wt[o]) >= 0.5 * wt.sum())[0][0]]
        mine.append(min(med, 1e9))
        old.append(min(float(r["median_time_caught"]), 1e9))
    close("D found.csv with its intervals", mine, old, 1e-8)
    mine, old = [], []
    for r in table(run / "bursts.csv"):
        mine += three(burst(r["fault"], r["policy"], int(r["inferences"]), T.index(float(r["t_rel"]))))
        old += [float(r[x]) for x in ("caught", "lo", "hi")]
    close("D bursts.csv with its intervals", mine, old, 1e-8)
    i, h = T.index(e["t_primary"]), e["horizon"][-1]
    G = lambda f, p, h_: got(f, p, h_, i)  # noqa: E731
    est = {"P1": G("adc_6_1", "online_p1", 100) - G("adc_6_1", "periodic", 100), "P2": G("adc_6_1", "online_p1", 100) - G("adc_6_1", "bits_100", 100),
           "P3": G("data_line_open", "online_p1", h) - G("data_line_open", "periodic", h),
           "P4": burst("adc_6_1", "online_p1", 100, i) - burst("adc_6_1", "probe+bits", 100, i),
           "P5": per_image("declared", "online_p1", i) - per_image("caught", "online_p1", i),
           "P6": G("data_line_open", "online_p1", 1000) - G("data_line_open", "bits_100", 1000)}
    prim = {r["id"]: r for r in table(run / "primary.csv")}
    p_ = {k: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k, v in est.items()}
    holm, run_max = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        run_max = max(run_max, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = run_max
    close("D primary.csv: estimates, intervals, p values", np.concatenate([three(est[k]) + [p_[k], holm[k]] for k in est]),
          np.concatenate([[float(prim[k][c]) for c in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for k in est]), 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


def fault_codes(A, X, S, f, fp, cd):
    """Codes of the 16 data columns of the group with the fault f."""
    g, j1 = fp["g"], fp["j1"]
    c = cd[:, g * M:g * M + M].copy()
    P, N = S[0][:, g * M:g * M + M].copy(), S[1][:, g * M:g * M + M].copy()
    if f.startswith("adc_"):
        c[:, j1] = c17.set_bit(c[:, j1], int(f.split("_")[1]), int(f.split("_")[2]))
        return c
    if f == "data_dead":
        c[:, j1] = 0
        return c
    if f.startswith("checksum"):
        return c
    if f in ("data_line_open", "data_line_half"):
        (P if fp["pol"] == 0 else N)[slice(A.R // 2, None) if f.endswith("half") else slice(None), j1] = 0
    if f == "data_group8_stuck":
        for i, j in zip(fp["i8"], fp["j8"]):
            t = A.tp[i, g * M + j]
            P[i, j] = 1.0 if t - c17.GMIN < 1.0 - t else c17.GMIN
    y = X @ (P - N)
    if f == "data_short":
        y[:, j1] = y[:, fp["near"]] = (y[:, j1] + y[:, fp["near"]]) / 2
    if f == "offset_8":
        y[:, j1] += 8 * A.q
    return adc(y, A.q, 8)


if __name__ == "__main__":
    sys.exit(main())
