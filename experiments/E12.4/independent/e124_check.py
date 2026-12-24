#!/usr/bin/env python3
"""Independent check of an E12.4 run, written from experiments/E12.4/E12_4_protocol.md and the plan; the experiment code is
not used. Network and arrays are those of the checks of E17 and E12.3.

  A  hashed inputs of the run
  B  statistics of the limits for one development tile, tolerances
  C  inputs of two tiles in the first images of a part; reports, checks and declarations of all their groups
  D  faults and bursts of two arrays
  E  every table from the records, with intervals, upper bounds and the primary claims

    python experiments/E12.4/independent/e124_check.py --run results/E12.4/<runstamp> [--e17 results/E17/<runstamp>]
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
from scipy.special import gammaincinv  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent"), str(REPO / "experiments" / "E12.3" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import M, close, draws, line, ss, table  # noqa: E402
from e123_check import World, fault_codes  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402


def groups(A):
    return [np.r_[g * M:g * M + M, A.C + g] for g in range(A.K)]


def kept(W, Xt, S, k):
    """Largest rms error of a column of each group in the stored inferences over that of the renewal."""
    cd, ck = W.A.codes(Xt, S)
    r = np.sqrt((W.err(Xt, cd, ck, k["kap"]) ** 2).mean(axis=0)) / k["e"]
    return np.array([r[c].max() for c in groups(W.A)])


def moved(W, codes, k):
    y, y0 = codes.astype(float), k["y"]
    d = np.abs(y - (y @ y0) / (y0 @ y0) * y0) / np.abs(y0).mean()
    return d.reshape(W.A.K, M).max(axis=1)


def reports(z, lim):
    """First inference of every window of 100 at which a sum passes its limit."""
    out = []
    for w in range(len(z) // 100):
        x = z[100 * w:100 * w + 100].astype(np.float32).astype(float)
        h = np.nonzero((np.abs(np.cumsum(x)) > 100 * lim[0]) | (np.cumsum(x * x) > 100 * lim[1]))[0]
        out += [100 * w + int(h[0])] if h.size else []
    return out


def judge(at, E, e_ref, tol, nv, delay, bad):
    """(report, first check, short, stored, twice) for every report. E: squared errors of the group's 17 columns."""
    N, out = len(E), []

    def fails(j):
        j = min(j + 1, N - nv)
        return bool((np.sqrt(E[j:j + nv].mean(axis=0)) > tol * e_ref).any())
    for j in at:
        a = fails(j)
        in_ = a and j + delay + nv < N
        s = in_ and fails(j + delay)
        out.append((j, a, s, bool(in_ and bad), bool(s and bad)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e12_4"]
    r17, r123 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"], REPO / "results" / "E12.3" / P["e12_3_run"]
    p17, p123 = (json.loads((r / "config.json").read_text(encoding="utf-8"))["plan"] for r in (r17, r123))
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    seed, s17, T, T17, faults, nl = e["seed_base"], p17["e17"]["seed_base"], e["t"], p17["e17"]["t"], P["faults"], p17["e15"]["n_learn"]
    s3 = 20261249 if P["smoke"] else p123["e12_3"]["seed_base"]
    corr = {a[0]: a[2] for a in p17["arms"]}[p17["main"][0]]
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu = J["blocks"]["dev"], J["blocks"]["use"]
    sd, su = [b[0].split(".")[0] for b in bd], [b[0].split(".")[0] for b in bu]
    stages = [s for s in c17.STAGES if s in su]
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    nv, delay, step = e["n_verify"], e["delay"], e["period_tests"]
    state = lambda A, t, rng: A.state(t, rng.standard_normal((2,) + A.gp.shape))  # noqa: E731
    # B
    b, v1, v2 = len(bd) // 2, [], []
    for d in range(p17["e17"]["dev_chips"]):
        W, rng = World(net, des, bd, "dev", b, d, s17), ss(seed, 2, 0, b, d)
        Xs = np.load(r17 / "partial" / f"dev_{d}.npz")[f"store_0_{b}"] / 255.0
        for t in T:
            k = W.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], rng, corr)
            for _ in range(e["dev_states"]):
                S = state(W.A, t, rng)
                v1.append(kept(W, Xs[nl:], S, k))
                v2.append(moved(W, W.A.codes(W.A.p[None], S)[0][0], k))
    old = np.load(run / "records" / f"dev_{b}.npz")
    close(f"B development tile {b}: errors in the stored inferences, changes of the probe", np.r_[np.ravel(v1), np.ravel(v2)], np.r_[old["stored"].ravel(), old["move"].ravel()], 1e-6)
    devs, tol, tab = [dict(np.load(run / "records" / f"dev_{i}.npz")) for i in range(len(bd))], {}, {r["stage"]: r for r in table(run / "tolerances.csv")}
    many = {r["stage"]: float(r["many"]) for r in table(r123 / "tolerances.csv")}
    for s in stages:
        top = lambda key, a: float(np.sort(np.concatenate([devs[i][key].ravel() for i in range(len(bd)) if sd[i] == s]))[::-1]      # noqa: E731,B023
                                   [int(a * sum(devs[i][key].size for i in range(len(bd)) if sd[i] == s) + 1e-9)])
        tol[s] = {"many": many[s], "stored": top("stored", e["alpha_stored"]), "move": top("move", e["alpha_probe"])}
    close("B tolerances.csv", [x for s in stages for x in tol[s].values()], [float(tab[s][k]) for s in stages for k in tol[s]], 1e-6)
    lim = {r["stage"]: (float(r["running_sum"]), float(r["sum_of_squares"])) for r in table(r17 / "limits.csv")
           if r["arm"] == p17["main"][0] and r["limits"] == "stage" and r["rule"] == "p1_shrunk"}
    # C
    i, n_img = len(T) - 1, e["images"] // e["segments"]
    i17, Z = T17.index(T[i]), np.load(run / "records" / f"healthy_0_{i}_0.npz")
    order = ss(20261236, 1).permutation(len(net.y))
    idx, few = order[e["first_image"]:e["first_image"] + n_img], 50
    R, seq, cnt = c17.Ranges(net, order[:500], p17["e17"]["n_store"]), (s17, 9, 1, 0), {0: [0, 0], len(bu) - 1: [0, 0]}
    gain, G = c17.gain_of(R, c17.chip_state(net, seq, max(T[i] / 2, 1.0), 1 + 2 * i17)), c17.chip_state(net, seq, T[i], 2 + 2 * i17)

    def tap(n, inp):
        for b in cnt:
            if bu[b][0] == n:
                u, h, w = net.cols(n, inp)
                mine = np.rint(np.clip(u[:, bu[b][1]:bu[b][1] + 128] / R.a[n], 0, 1) * 255)
                cnt[b] = [cnt[b][0] + int((mine != Z[f"x{b}"][:len(mine)]).sum()), cnt[b][1] + mine.size]
    net.run(net.x(idx[:few]), c17.analog(net, R, G, gain, tap))
    for b, (bad, n) in cnt.items():
        line(f"C chip 0, t/t0 {T[i]:g}, tile {b}: inputs in the first {few} images", n, 0 if bad <= 0.2 * n else bad, f"[{bad} changed by rounding]")
    for b in cnt:
        W, X = World(net, des, bu, "use", b, 0, s17), Z[f"x{b}"]
        A, st, Xs = W.A, W.st, np.load(r17 / "partial" / "use_0.npz")[f"store_{i17}_{b}"] / 255.0
        k = W.renew(max(T[i] / 2, 1.0), Xs[:nl], Xs[nl:], ss(seed, 3, b, 0, i), corr)
        S = state(A, T[i], ss(seed, 4, b, 0, i, 0))
        sp = np.sqrt((k["ms"]["p1"].mean() + k["ms"]["p1"]) / 2)
        zz, EE = [], []
        for j in range(0, len(X), 20000):
            x = X[j:j + 20000] / 255.0
            cd, ck = A.codes(x, S)
            zz.append(A.z("p1", x, *A.parts(cd, ck), k, slice(None)) / sp)
            EE.append(W.err(x, cd, ck, k["kap"]) ** 2)
        zz, EE = np.concatenate(zz), np.concatenate(EE).astype(np.float32).astype(float)
        bad, far = kept(W, Xs[nl:], S, k) > tol[st]["stored"], moved(W, A.codes(A.p[None], S)[0][0], k) > tol[st]["move"]
        ph, last, mine = int(ss(seed, 5, b, 0).integers(step)), len(X) - delay - nv - 1, np.zeros((2, 8, 6), int)
        for g, c in enumerate(groups(A)):
            for p, at in enumerate((reports(zz[:, g], lim[st]), range(ph, len(X), step) if far[g] else [])):
                r = [x for x in judge(at, EE[:, c], k["e"][c], tol[st]["many"], nv, delay, bad[g]) if x[0] <= last]
                mine[p, g] = [last + 1, len(r)] + [sum(x[q] for x in r) for q in (1, 2, 3, 4)]
        line(f"C chip 0, t/t0 {T[i]:g}, tile {b}: counts of all groups", mine.size, int((mine != Z["counts"][b]).sum()))
    # D
    nb = {"faults": [0, 0], "bursts": [0, 0]}
    N = p17["e15"]["eval_runs"][0] * p17["e15"]["eval_runs"][1]
    for b, d in ((1, 0), (len(bu) - 2, min(1, e["fault_chips"] - 1))):
        W, U, F = World(net, des, bu, "use", b, d, s17), np.load(r17 / "partial" / f"use_{d}.npz"), np.load(run / "records" / f"fault_{b}.npz")
        A, st, g = W.A, W.st, W.fp["g"]
        r0, c3 = ss(s3, 4, b, d), p123["e12_3"]
        r0.integers(0, c3["period_check"], A.K), r0.integers(0, c3["period_probe"]), [r0.integers(0, w) for w in c3["bit_windows"]]
        onset, cols = int(r0.integers(0, 1000)), groups(A)[g]
        starts = [r0.integers(0, 1000 - L + 1, 8) + 1000 * np.arange(8) for L in P["bursts"]]
        reads = np.arange(int(ss(seed, 5, b, d).integers(step)), N, step)
        for i, t in enumerate(T):
            i17, rng = T17.index(t), ss(s3, 3, b, d, ([1.0, 1e4] if P["smoke"] else c3["t"]).index(t))
            Xs, X = U[f"store_{i17}_{b}"] / 255.0, U[f"use_{i17}_{b}"] / 255.0
            k = W.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], rng, corr)
            S = state(A, t, rng)
            sp = np.sqrt((k["ms"]["p1"].mean() + k["ms"]["p1"]) / 2)[g]

            def see(f):
                def codes(X_):
                    cd, ck = A.codes(X_, S)
                    if f is None:
                        return cd, ck
                    Xf, cf, _ = A.fault(X_, S, f, W.fp, cd, ck, None)
                    cd1, ck1 = cd.copy(), ck.copy()
                    ck1[:, g] = np.rint(cf[:, 0] * 4 / A.q)
                    cd1[:, g * M:g * M + M] = fault_codes(A, Xf, S, f, W.fp, cd)
                    return cd1, ck1
                cd, ck = codes(X)
                z = A.z("p1", X, *A.parts(cd, ck), k, slice(None))[:, g] / sp
                c2, k2 = codes(Xs[nl:])
                r = (np.sqrt((W.err(Xs[nl:], c2, k2, k["kap"]) ** 2).mean(axis=0)) / k["e"])[cols].max()
                far = moved(W, codes(A.p[None])[0][0], k)[g] > tol[st]["move"]
                if f:
                    for ref in P_REF:
                        u = ref
                        if f.startswith("adc"):
                            u = int(c17.set_bit(np.array([ref]), int(f[4]), int(f[6]))[0])
                        u = {"offset_8": ref + 8, "data_dead": 0}.get(f, u)
                        far = far or abs(u - ref) > e["reference_steps"]
                return z, W.err(X, cd, ck, k["kap"])[:, cols] ** 2, far, r > tol[st]["stored"]
            P_REF = (85, -86)
            h = see(None)
            for fi, f in enumerate(faults):
                u = see(f)

                def play(on):
                    z, E = np.where(on, u[0], h[0]), np.where(on[:, None], u[1], h[1])
                    a1, a2 = reports(z, lim[st]), [int(j) for j in reads if (u[2] if on[j] else h[2])]
                    return [judge(a, E, k["e"][cols], tol[st]["many"], nv, delay, u[3]) for a in (a1, a2, sorted(a1 + a2))]
                for p, r in enumerate(play(np.arange(N) >= onset)):
                    hit = [x for x in r if x[0] >= onset]
                    mine = [next((x[0] + nv - onset for x in hit if x[1]), -1)] + [next((x[0] + delay + nv - onset for x in hit if x[q]), -1) for q in (2, 3, 4)]
                    nb["faults"][0] += 4
                    nb["faults"][1] += int((np.array(mine) != np.r_[F["t_caught"][i, d, fi, p], F["t_declared"][i, d, fi, p]]).sum())
                if f in P["burst_faults"]:
                    for li, L in enumerate(P["bursts"]):
                        on = np.zeros(N, bool)
                        for s0 in starts[li]:
                            on[s0:s0 + L] = True
                        for p, r in enumerate(play(on)):
                            for si, s0 in enumerate(starts[li]):
                                nb["bursts"][0] += 1
                                nb["bursts"][1] += any(s0 <= x[0] < s0 + L and x[1] for x in r) != bool(F["burst"][i, d, P["burst_faults"].index(f), li, si, p])
    for what, (n, bad) in nb.items():
        line(f"D {what}: every policy for two arrays", n, bad)
    # E
    B, layer = e["n_boot"], [b[0] for b in bu]
    Wt, su_ = draws(su, B, seed, 11, 0), np.array(su)
    tw, chk = np.array([J["tiles"][n] / layer.count(n) for n in layer]), {s: float(J["checks"][s]) for s in stages}
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    H = {i: np.array([np.load(run / "records" / f"healthy_{c}_{i}_{s}.npz")["counts"] for c in range(e["chips"]) for s in range(e["segments"])]) for i in range(len(T))}
    mine, old = [], []
    for r in table(run / "healthy.csv"):
        x = H[T.index(float(r["t_rel"]))][:, :, P["policies"].index(r["policy"])]                    # parts x tiles x groups x 6
        n = x[..., 0].sum(axis=(0, 2)).astype(float)
        mine += [n.sum(), sum(b[3] // 16 for b in bu) * e["chips"]]
        old += [float(r["group_inferences"]), float(r["array_groups"])]
        for q, name in enumerate(("reported", "caught", "declared_short", "declared_stored", "declared_twice"), 1):
            y = x[..., q].sum(axis=(0, 2)).astype(float)
            rate = sum(chk[s] * (Wt[:, su_ == s] @ y[su_ == s]) / (Wt[:, su_ == s] @ n[su_ == s]) for s in stages)
            w = np.array([chk[s] / n[su_ == s].sum() for s in su])
            k_, v, m = (w * y).sum(), (w ** 2 * y).sum(), w.max()
            shape, scale = (k_ + m) ** 2 / (v + m ** 2), (v + m ** 2) / (k_ + m)
            per = x[..., q].reshape(e["chips"], e["segments"], len(bu), 8).sum(axis=1)
            mine += three(rate) + [y.sum(), (per > 0).sum(), scale * gammaincinv(shape, 0.95), rate[0] * e["images_per_second"] * 86400]
            old += [float(r[f"{name}_{c}"]) for c in ("per_image", "per_image_lo", "per_image_hi", "events", "groups", "per_image_upper95", "per_day")]
    close("E healthy.csv with intervals and upper bounds", mine, old, 1e-7)
    F = [dict(np.load(run / "records" / f"fault_{b}.npz")) for b in range(len(bu))]
    tiled = lambda v: ((Wt * tw) @ v) / (Wt * tw).sum(axis=1)  # noqa: E731
    share = lambda key, i, fi, p, h, *j: np.array([np.mean([0 <= x <= h for x in f[key][(i, slice(None), fi, p, *j)]]) for f in F])  # noqa: E731
    pol, sec, hz = P["policies"], P["second"], e["horizon"]
    mine, old = [], []
    for r in table(run / "found.csv"):
        i, fi, p = T.index(float(r["t_rel"])), faults.index(r["fault"]), pol.index(r["policy"])
        for h in hz:
            mine, old = mine + three(tiled(share("t_caught", i, fi, p, h))), old + [float(r[f"caught_{h}{x}"]) for x in ("", "_lo", "_hi")]
        for j, s in enumerate(sec):
            mine, old = mine + three(tiled(share("t_declared", i, fi, p, hz[-1] + delay, j))), old + [float(r[f"declared_{s}{x}"]) for x in ("", "_lo", "_hi")]
    close("E found.csv with its intervals", mine, old, 1e-8)
    burst = lambda i, f, L, p: tiled(np.array([z["burst"][i, :, P["burst_faults"].index(f), P["bursts"].index(L), :, pol.index(p)].mean() for z in F]))  # noqa: E731
    mine, old = [], []
    for r in table(run / "bursts.csv"):
        mine, old = mine + three(burst(T.index(float(r["t_rel"])), r["fault"], int(r["inferences"]), r["policy"])), old + [float(r[x]) for x in ("caught", "lo", "hi")]
    close("E bursts.csv with its intervals", mine, old, 1e-8)
    hw = {}
    net.run(net.x(order[:1]), net.plain(lambda n, v: hw.setdefault(n, net.cols(n, v)[1:])))
    F3 = [] if P["smoke"] else [np.load(r123 / "records" / f"tile_{b}.npz")["t_caught"] for b in range(len(bu))]
    mine, old = [], []
    for r in table(run / "by_stage.csv"):
        i, fi, ids = T.index(float(r["t_rel"])), faults.index(r["fault"]), [b for b in range(len(bu)) if su[b] == r["stage"]]
        for n in (1, 10):
            v = []
            for b in ids:
                x = F[b]["t_caught"][i, :, fi, pol.index(r["policy"])] if r["policy"] in pol else F3[b][i, :, fi, p123["policies"].index(r["policy"])]
                v.append(np.mean((x >= 0) & (x <= n * hw[layer[b]][0] * hw[layer[b]][1])))
            mine, old = mine + [np.mean(v)], old + [float(r[f"caught_within_{n}_image{'s' if n > 1 else ''}"])]
    close("E by_stage.csv", mine, old, 1e-8)
    i, est = T.index(e["t_primary"]), {}
    c = lambda f, p, h: tiled(share("t_caught", i, faults.index(f), pol.index(p), h))  # noqa: E731
    est["P1"], est["P2"] = (c(f, "tests_100", 100) - c(f, "online_p1", 100) for f in ("data_line_open", "adc_6_1"))
    est["P3"], est["P4"] = (burst(i, "adc_6_1", L, "online_p1") - burst(i, "adc_6_1", L, "tests_100") for L in (50, 100))
    est["P5"] = tiled(share("t_declared", i, faults.index("data_dead"), 0, hz[-1] + delay, 1)) - tiled(share("t_declared", i, faults.index("data_dead"), 0, hz[-1] + delay, 0))
    p_ = {q: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for q, v in est.items()}
    holm, m = {}, 0.0
    for j, q in enumerate(sorted(p_, key=lambda q: p_[q])):
        m = max(m, min(1.0, p_[q] * (len(p_) - j)))
        holm[q] = m
    prim = table(run / "primary.csv")
    close("E primary.csv: estimates, intervals, p values", [three(est[r["id"]]) + [p_[r["id"]], holm[r["id"]]] for r in prim],
          [[float(r[x]) for x in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for r in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
