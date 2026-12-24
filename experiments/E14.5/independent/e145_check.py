#!/usr/bin/env python3
"""Independent check of an E14.5 run, written from experiments/E14.5/E14_5_protocol.md and the plan; the experiment code
is not used. The array at a temperature is that of the check of E16.

  A  hashed inputs of the run
  B  comparisons of healthy development arrays at every renewal
  C  two arrays: comparisons under every fault at every renewal and after every temperature step, windows in use
  D  limits and every table from the records, with intervals and the primary claims

    python experiments/E14.5/independent/e145_check.py --run results/E14.5/<runstamp> [--e17 results/E17/<runstamp>]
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
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent"), str(REPO / "experiments" / "E16" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import close, draws, line, table  # noqa: E402
import e16_check as c16  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

FOUR = ["probe", "spread", "column", "row"]


class Chip(c16.Chip):
    """The array with a fault of the size self.size, and the mean square of the probe-corrected residual."""
    fault, size, at = None, 0.0, None

    def raw(self, X, S):
        (rp, _), (rn, _) = S
        if self.size and self.fault == "word_line":
            X = np.where(np.arange(128) == self.at["i1"], X * (1 - self.size), X)
        p, n = rp, rn
        if self.size and self.fault in ("data_line", "data_column"):
            j, keep = 16 * self.at["g"] + self.at["j1"], np.ones(rp.shape[1])
            keep[j] = 1 - self.size
            if self.fault == "data_column" or self.at["pol"] == 0:
                p = rp * keep
            if self.fault == "data_column" or self.at["pol"] == 1:
                n = rn * keep
        y = X @ (p - n)
        if self.size and self.fault == "offset":
            y[:, 16 * self.at["g"] + self.at["j1"]] += 16 * self.size * self.q
        return y, None

    def after(self, *a):
        v = super().after(*a)
        self.six = np.array([np.mean(x ** 2, axis=0) for x in v])
        return v

    def keep(self, t, Xl, Xt, gen):
        """What a renewal keeps, times its drift compensation."""
        seen, st = [], self.state
        self.state = lambda *a: seen.append(st(*a)) or seen[-1]
        kr = self.renewal(t, Xl, Xt, False, gen)
        self.state = st
        ms, h = self.six[1], kr["kap"]
        code, _, _ = self.out(self.p[None], seen[0], False, None)
        z8, z10, _ = self.out(np.zeros((1, 128)), seen[0], False, None)
        cd, ck, _ = self.out(Xt, seen[1], False, None)
        W = 0.95 * np.hstack([self.W, np.clip(self.W.reshape(128, -1, 16).mean(axis=2), -1, 1)])
        e2 = np.mean((h * self.q * np.hstack([cd, ck / 4]) - Xt @ W) ** 2, axis=0)
        data = np.arange(e2.size) < self.C
        return kr, {"p": h * kr["p1"], "ms": h * h * ms, "sp": h * np.sqrt((ms + ms.mean()) / 2), "code": h * code[0].astype(float), "h": h, "e2": e2,
                    "ref": (e2 + np.where(data, e2[data].mean(), e2[~data].mean())) / 2, "zero": max(np.abs(z8).max(), np.abs(z10).max() / 4)}


def four(a, b, W):
    d = a["code"] - (a["code"] * b["code"]).sum() / (b["code"] ** 2).sum() * b["code"]
    n = np.sqrt((W ** 2).sum(axis=1))
    row = np.max(np.abs(W @ d)[n > 0] / n[n > 0])
    return [np.max(np.abs(a["p"] - b["p"]) / b["sp"]), np.max(a["ms"] / b["ms"]), np.abs(d).max() / np.abs(b["code"]).mean(), row / (math.sqrt(np.median(d * d) / 0.455) + 0.3 * a["h"])]


def ten(a, last, first, W):
    return four(a, last, W) + four(a, first, W) + [math.sqrt(np.max(a["e2"] / first["ref"])), a["zero"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e14_5"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    s17, nl, seed, N = p17["e17"]["seed_base"], p17["e15"]["n_learn"], e["seed_base"], e["renewals"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J, J17 = (json.loads((r / "partial" / "blocks.json").read_text(encoding="utf-8")) for r in (run, r17))
    part = J["part"]
    dev, use = J["blocks"]["dev"], J["blocks"][part]
    num = {k: [J17["blocks"][k].index(b) for b in J["blocks"][k]] for k in ("dev", part)}
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    wt = lambda b: net.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]  # noqa: E731

    def array(b, k, kind, n):
        A = Chip(wt(b), des[f"{kind}{n}"] / 255.0, {"noise_corr": (0.65, 0.0), "dT": 1.0}, c16.plan15.E15Config(), c16.plan_file.E16Config(),
                 c16.ss(seed, 1, *k), c16.ss(seed, 5, *k), c16.E9Config().g_ref)
        A.W = wt(b)
        return A
    # B
    for b in (0, len(dev) - 1):
        n, rec = num["dev"][b], np.load(run / "records" / f"dev_{b}.npz")["stats"]
        mine, d = np.full((N, 10), np.nan), e["dev_draws"] - 1
        Xs = np.load(r17 / "partial" / f"dev_{d % min(e['dev_draws'], p17['e17']['dev_chips'])}.npz")[f"store_0_{n}"] / 255.0
        A, gen, seq = array(dev[b], (0, n, d), "dev", n), c17.ss(seed, 2, 0, n, d), []
        for i in range(N):
            seq.append(A.keep(2.0 ** i, Xs[:nl], Xs[nl:], gen)[1])
            if i:
                mine[i] = ten(seq[i], seq[i - 1], seq[0], A.W)
        close(f"B development tile {b}, array {d}: ten comparisons at every renewal", mine[1:], rec[d, 1:], 2e-5)
    # C
    lim17 = {r["stage"]: (float(r["running_sum"]), float(r["sum_of_squares"])) for r in table(r17 / "limits.csv")
             if r["arm"] == p17["main"][0] and r["limits"] == "stage" and r["rule"] == "p1_shrunk"}
    cases = [("none", 1)] + [(f, n) for f in P["faults"] for n in P["renewals_to_full_size"]]
    for b, c in ((0, 0), (len(use) - 1, e["chips"] - 1)):
        n, B, Z = num[part][b], use[b], np.load(run / "records" / f"tile_{b}.npz")
        U, ages = np.load(r17 / "partial" / f"{part}_{c}.npz"), np.array(p17["e17"]["t"])
        A = array(B, (1, n, c), part, n)
        A.at = c17.site(s17, n, c, 128, B[3] // 16)
        g, l_ = A.at["g"], lim17[B[0].split(".")[0]]
        near = [0 if part == "dev" else int(np.argmin(np.abs(np.log(ages) - i * math.log(2)))) for i in range(N)]
        S, W, T = [], [0, 0], []
        for f, k in cases:
            A.fault, seq = f, []
            for i in range(N):
                A.size = 0.0 if f == "none" else min(1.0, i / k)
                Xs, X = U[f"store_{near[i]}_{n}"] / 255.0, U[f"use_{near[i]}_{n}"] / 255.0
                if i:
                    A.rho = 0
                    cd, ck, _ = A.out(X, A.state(2.0 ** i, c17.ss(seed, 3, n, c, i)), False, None)
                    v = c17.three((A.after(X, *A.net(cd, ck), kr, None)[1] / (seq[-1]["sp"] / seq[-1]["h"]))[:, [g]])[..., 0, :2]
                    hit = (v[:, 0] > l_[0]) | (v[:, 1] > l_[1])
                    W = [W[0] + hit.size, W[1] + int((hit != Z["windows"][cases.index((f, k)), c, i]).sum())]
                kr, s = A.keep(2.0 ** i, Xs[:nl], Xs[nl:], c17.ss(seed, 2, 1, n, c, i))
                seq.append(s)
                S.append(ten(s, seq[-2], seq[0], A.W) if i else [np.nan] * 10)
                if f == "none" and i in e["steps_at"]:
                    for fi, ft in enumerate(("none", "data_line")):
                        for di, dT in enumerate(P["temperature_steps"]):
                            A.fault, A.size, A.dT = ft, float(fi), dT
                            h = A.keep(2.0 ** i, Xs[:nl], Xs[nl:], c17.ss(seed, 4, n, c, i, di))[1]
                            T.append((ten(h, s, seq[0], A.W), Z["temperature"][fi, e["steps_at"].index(i), di, c]))
                    A.fault, A.size, A.dT = f, 0.0, 0.0
        S = np.array(S).reshape(len(cases), N, 10)
        close(f"C tile {b}, chip {c}: comparisons under every fault", S[:, 1:], Z["stats"][:, c, 1:], 2e-5)
        close(f"C tile {b}, chip {c}: comparisons after a temperature step", [x for x, _ in T], [y for _, y in T], 2e-5)
        line(f"C tile {b}, chip {c}: windows in use reported", W[0], W[1])
    # D
    names = [f"{r}_{k}" for r in ("last", "first") for k in FOUR] + ["weights", "zero"]
    sd, su, L = [b[0].split(".")[0] for b in dev], [b[0].split(".")[0] for b in use], {}
    for s in dict.fromkeys(sd):
        D = np.vstack([np.load(run / "records" / f"dev_{b}.npz")["stats"] for b in range(len(dev)) if sd[b] == s]).astype(float)
        top = lambda v, q: np.sort(v)[math.ceil(round(q * len(v), 9)) - 1]  # noqa: E731
        for i in range(1, N):
            L[s, i] = [top(D[:, 1:, j].ravel(), 0.9975) if j < 4 else 4.0 if j == 9 else top(D[:, i, j], 0.99 if j == 8 else 0.9975) for j in range(10)]
    rows = table(run / "limits.csv")
    close("D limits.csv", [L[r["stage"], int(r["renewal"])] for r in rows], [[float(r[n]) for n in names] for r in rows])
    Z = [dict(np.load(run / "records" / f"tile_{b}.npz")) for b in range(len(use))]
    pick = {k: [names.index(x) for x in v] for k, v in P["comparisons"].items()}
    over = np.array([[[[z["stats"][ci, c, i] > L[su[b], i] if i else [False] * 10 for i in range(N)] for c in range(e["chips"])] for ci in range(len(cases))]
                     for b, z in enumerate(Z)])
    busy = np.array([z["windows"].mean(axis=-1) >= 0.1 for z in Z])
    busy[..., 0] = False
    H = {k: over[..., v].any(axis=-1) for k, v in pick.items()} | {"in_use": busy}
    layer = [b[0] for b in use]
    tw, Wt = np.array([J["tiles"][x] / layer.count(x) for x in layer]), draws(su, e["n_boot"], seed, 11, 0)
    net_ = lambda x: (Wt @ (tw * x)) / (Wt @ tw)  # noqa: E731
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    stages = [s for s in c17.STAGES if s in su]
    st = lambda x: [np.mean([y for y, z in zip(x, su) if z == s]) for s in stages]  # noqa: E731
    num_ = lambda r, k: [float(r[x]) for x in k]  # noqa: E731
    till = lambda k, ci, m: H[k][:, ci, :, 1:m + 1].any(axis=-1).mean(axis=-1)  # noqa: E731
    mine, old = [], []
    for r in table(run / "healthy.csv"):
        x = H[r["compared"]][:, 0, :, 1:].mean(axis=(1, 2)) if r["arrays_reported_at"] == "one renewal" else till(r["compared"], 0, N - 1)
        mine, old = mine + three(net_(x)) + st(x), old + num_(r, ["tiles", "lo", "hi"] + stages)
    close("D healthy.csv with its intervals", mine, old, 1e-8)
    mine, old = [], []
    for r in table(run / "growing.csv"):
        k = int(r["renewals_to_full_size"])
        m = {"half": math.ceil(k / 2), "full": k, "end": N - 1}[r["until"]]
        x = till(r["compared"], cases.index((r["fault"], k)), m)
        mine += three(net_(x)) + [net_(till(r["compared"], 0, m))[0], m] + st(x)
        old += num_(r, ["tiles", "lo", "hi", "without_fault", "renewal"] + stages)
    close("D growing.csv with its intervals", mine, old, 1e-8)
    warm = lambda fi, i, di, k: np.array([(z["temperature"][fi, e["steps_at"].index(i), di] > np.array(L[su[b], i]))[:, pick[k]].any(axis=1).mean()  # noqa: E731
                                          for b, z in enumerate(Z)])
    mine, old = [], []
    for r in table(run / "temperature.csv"):
        i, fi = int(r["renewal"]), ["none", "data_line"].index(r["fault"])
        x = warm(fi, i, P["temperature_steps"].index(float(r["step_K"])), r["compared"])
        mine += three(net_(x)) + st(x) + ([net_(H[r["compared"]][:, 0, :, i].mean(axis=1))[0]] if fi == 0 else [])
        old += num_(r, ["tiles", "lo", "hi"] + stages + (["without_step"] if fi == 0 else []))
    close("D temperature.csv with its intervals", mine, old, 1e-8)
    k, i = max(P["renewals_to_full_size"]), e["steps_at"][-1]
    diff = lambda f, a, b: till(a, cases.index((f, k)), N - 1) - till(b, cases.index((f, k)), N - 1)  # noqa: E731
    est = {"P1": diff("data_line", "weights", "last"), "P2": diff("data_line", "first", "last"), "P3": diff("data_column", "weights", "last"),
           "P4": diff("word_line", "first", "last"), "P5": H["weights"][:, 0, :, 1:].mean(axis=(1, 2)) - 0.01, "P6": warm(0, i, 0, "last") - H["last"][:, 0, :, i].mean(axis=1)}
    est = {q: net_(x) for q, x in est.items()}
    p_ = {q: max(2 / e["n_boot"], min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for q, v in est.items()}
    holm, m = {}, 0.0
    for j, q in enumerate(sorted(p_, key=lambda q: p_[q])):
        m = max(m, min(1.0, p_[q] * (len(p_) - j)))
        holm[q] = m
    prim = table(run / "primary.csv")
    close("D primary.csv: estimates, intervals, p values", [three(est[r["id"]]) + [p_[r["id"]], holm[r["id"]]] for r in prim],
          [num_(r, ("estimate", "lo", "hi", "p_at_most", "p_holm")) for r in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
