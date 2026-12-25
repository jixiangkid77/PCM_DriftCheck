#!/usr/bin/env python3
"""Independent check of an E16.3 run, written from experiments/E16.3/E16_3_protocol.md and the plan; the experiment code is
not used. The array under a condition is that of the checks of E16.1 and E16.2; the variance law is integrated here from the
device formulas of the check of E9.

  A  hashed inputs of the run
  B  mean squares of two tiles on one chip each under every condition, and the widths of the law of the other device models
  C  every table from the records, with intervals and the primary claims

    python experiments/E16.3/independent/e163_check.py --run results/E16.3/<runstamp>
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
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E16", "E16.1", "E16.2", "E9")]
import e17_check as c17  # noqa: E402
from e17_check import GMIN, M, close, draws, line, table  # noqa: E402
import e16_check as c16  # noqa: E402
import e161_check  # noqa: E402
import e162_check  # noqa: E402
from e9_check import Device  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

FAULTS = c16.FAULTS
CHIP = {"E16.1": e161_check.Chip, "E16.2": e162_check.Chip}
P1 = e161_check.RULE["p1_shrunk"]


def moments(dev, v, t, n=801):
    """Mean and variance of the difference of the two devices that store v, read at the age t."""
    x = np.linspace(-8.0, 8.0, n)
    w = np.exp(-x * x / 2)
    w /= w.sum()
    mean, var = 0.0, 0.0
    for sign in (1, -1):
        u, back = np.unique(GMIN + (1 - GMIN) * np.maximum(sign * v, 0), return_inverse=True)
        a, b = [], []
        for h in np.array_split(u[:, None], max(len(u) // 2000, 1)):
            gp, nu = dev.program(h, x), dev.drift_nu(h, x[None])
            a.append((gp @ w) * (t ** -nu @ w))
            b.append(((gp ** 2 * (1 + (dev.F(t) * np.nan_to_num(dev.q(gp))) ** 2)) @ w) * (t ** (-2 * nu) @ w))
        a, b = np.concatenate(a), np.concatenate(b)
        back = back.reshape(np.shape(v))
        mean, var = mean + sign * a[back], var + (b - a ** 2)[back]
    return mean, var


def widths(dev, V, p, q, T, stores, n, seq):
    """Width of the law with the probe over that of t0, inputs of the last renewal: one row per age; stores: per age the inputs."""
    (R, C), out = V.shape, []
    K = C // M
    full = np.concatenate([V, np.clip(V.reshape(R, K, M).sum(axis=2) / M, -1, 1)], axis=1)
    tp, tn = GMIN + (1 - GMIN) * np.maximum(full, 0), GMIN + (1 - GMIN) * np.maximum(-full, 0)
    group = lambda y: y[..., C:] - y[..., :C].reshape(*y.shape[:-1], K, M).mean(axis=-1)  # noqa: E731
    move = np.zeros((len(T), n))
    for d in range(n):
        r1, r2 = [np.random.default_rng(x) for x in np.random.SeedSequence([*seq, d]).spawn(2)]
        z = r1.standard_normal((4,) + full.shape)
        cells = [(dev.program(tp, z[0]), dev.drift_nu(tp, z[2])), (dev.program(tn, z[1]), dev.drift_nu(tn, z[3]))]

        def res(t):
            e = r2.standard_normal((2,) + full.shape)
            a, b = [dev.read(g, dev.drift(g, nu, t), t, e[i]) for i, (g, nu) in enumerate(cells)]
            return group(p @ (a - b))
        for i, t in enumerate(T):
            move[i, d] = np.mean((res(t) - res(max(t / 2, 1.0))) ** 2)
    for i, t in enumerate(T):
        m, v = moments(dev, full, t)
        mu, va, X = group(m), v[:, C:] + v[:, :C].reshape(R, K, M).sum(axis=2) / M ** 2, stores[i]
        a = X.sum(axis=1) / p.sum()
        Z = X - np.outer(a, p)
        G, a2 = Z.T @ Z / len(Z), np.mean(a ** 2)
        out.append(np.mean([mu[:, k] @ G @ mu[:, k] + np.diag(G) @ va[:, k] for k in range(K)]) + a2 * move[i].mean() + (1 + a2) * q ** 2 / 96)
    return np.sqrt(np.array(out) / out[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e, T, C, B = cfg["plan"], cfg["plan"]["e16_3"], cfg["plan"]["t"], cfg["plan"]["chips"], cfg["plan"]["e16_3"]["n_boot"]
    r17, r172 = REPO / "results" / "E17" / P["e17_run"], REPO / "results" / "E17.2" / P["e17_2_run"]
    old = {k: REPO / "results" / k / v for k, v in P["runs"].items()}
    plans = {k: json.loads((v / "config.json").read_text(encoding="utf-8"))["plan"] for k, v in old.items()}
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    e17, nl, s17 = p17["e17"], p17["e15"]["n_learn"], p17["e17"]["seed_base"]
    i17 = [e17["t"].index(t) for t in T]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bl, ids, cases = J["blocks"]["use"], P["tiles"], P["cases"]
    # B
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    for b, c in ((ids[1], C - 1), (ids[-1], 0)):
        ln, r0, c0, cb = bl[b]
        W, Xd, U, E = net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, np.load(r17 / "partial" / f"use_{c}.npz"), np.load(run / "records" / f"tile_{b}.npz")
        stores, ms, first = [U[f"store_{k}_{b}"] / 255.0 for k in i17], [], []
        for name, j, case in cases:
            p, image = plans[name], case in plans[name].get("images", [])
            cond = {k: tuple(v) if isinstance(v, list) else v for k, v in p["conditions"][j][1].items()} if not image else \
                {k: tuple(v) if isinstance(v, list) else v for k, v in p["conditions"][0][1].items()}
            Z = np.load(old[name] / "partial" / f"{case}_{c}.npz") if image else None
            A = CHIP[name](W, Xd, cond, c16.plan15.E15Config(), c16.plan_file.E16Config(), c16.ss(s17, 1, 1, b, c),
                           c16.ss(p[name.lower().replace(".", "_")]["seed_base"], 1, b, c, 0 if image else j), c16.E9Config().g_ref)
            f = c17.site(s17, b, c, 128, cb // 16)
            place = f["g"], f["i1"], f["j1"], f["i8"], f["j8"], f["pol"]
            for i, t in enumerate(T):
                gen = c17.ss(s17, 2, 1, b, c, i17[i])
                k = A.renewal(max(t / 2, 1.0), stores[i][:nl], stores[i][nl:], False, gen)
                if i == 0:
                    first.append(A.six[P1])
                last = A.six
                S, k = A.working(t, stores[i][:nl], stores[i][nl:], k, gen)
                ms.append((A.six if cond.get("renew") else last)[P1])
                X = (U[f"use_{i17[i]}_{b}"] if Z is None else Z[f"{t:g}_{b}"]) / 255.0
                cd, ck, z = A.out(X, S, False, None)
                A.broken(X, S, False, z, cd, ck, place)
                A.dT, A.sc = 0.0, 1.0
        close(f"B tile {b}, chip {c}, {len(cases)} cases: mean squares at the last renewal", np.array(ms).reshape(len(cases), len(T), -1), E["ms"][:, :, c], 1e-8)
        close(f"B tile {b}, chip {c}, {len(cases)} cases: mean squares at the renewal of t0", np.array(first), E["first"][:, c], 1e-8)
        tile = c17.Tile(W, Xd, (s17, 1, 1, b, 0))
        for mi, model in enumerate(P["own"]):
            close(f"B tile {b}, chip {c}: widths of the law of {model}", widths(Device(model), W, tile.p, tile.q, T, stores, e["law_draws"], (e["seed_base"], 5, b, mi)), E["law_own"][mi, :, c], 1e-4)
    # C
    su, layer = [bl[b][0].split(".")[0] for b in ids], [bl[b][0] for b in ids]
    stages = [s for s in c17.STAGES if s in su]
    Wt, recs = draws(su, B, e["seed_base"], 11, 0), [np.load(run / "records" / f"tile_{b}.npz") for b in ids]
    recs = [{k: z[k] for k in z.files} for z in recs]
    src = {n: [np.load(r / "records" / f"tile_{b}.npz") for b in ids] for n, r in old.items()}
    src = {n: [{k: z[k][:, plans[n]["rules"].index("p1_shrunk")].astype(float) for k in ("healthy", "faulty")} for z in v] for n, v in src.items()}
    law = [np.load(r172 / "records" / f"law_{b}.npz")["rho17"] for b in ids]
    main_arm = [x[0] for x in p17["arms"]].index(p17["main"][0])
    e172 = json.loads((r172 / "config.json").read_text(encoding="utf-8"))["plan"]["e17_2"]["t"]
    tw, ck = np.array([J["tiles"][n] / layer.count(n) for n in layer]), np.array([J["checks"][s] for s in stages], float)
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    s = lambda m: np.sqrt((m + m.mean(axis=-1, keepdims=True)) / 2)  # noqa: E731
    keep = {}

    def values(name, case, width, i):
        """Window values with the width asked for: per tile the healthy groups and the group with a fault."""
        key = name, case, width, i
        if key not in keep:
            ci = next(n for n, (a, _, b) in enumerate(cases) if (a, b) == (name, case))
            j, h, d = cases[ci][1], [], []
            for z, o, r in zip(recs, src[name], law):
                f = np.ones(z["ms"].shape[2:])
                if width != "measured":
                    rho = r[main_arm][1, 1, e172.index(T[i])][:C] if width == "law" else z["law_own"][P["own"].index(case), i]
                    f = s(z["ms"][ci, i]) / s(z["first"][ci]) / rho[:, None]
                x = o["healthy"][j, i] * f[:, None]
                y = o["faulty"][j, i] * np.array([f[c, g] for c, g in enumerate(z["group"])])[:, None, None]
                h.append((x > 1).mean())
                d.append((y > 1).mean(axis=(0, 1)))
            keep[key] = np.array(h), np.array(d)
        return keep[key]

    def rate(name, case, width, i):
        h = values(name, case, width, i)[0]
        st = {q: (Wt * h)[:, [x == q for x in su]].sum(axis=1) / Wt[:, [x == q for x in su]].sum(axis=1) for q in stages}
        return {**st, "network": sum(st[q] * w for q, w in zip(stages, ck / ck.sum()))}
    # a value at the limit may fall on either side of it after the change of the width
    mine, his = [], []
    for r in table(run / "rates.csv"):
        mine += three(rate(r["run"], r["condition"], r["width"], T.index(float(r["t_rel"])))[r["part"]])
        his += [float(r[q]) for q in ("windows_reported", "lo", "hi")]
    close("C rates.csv with its intervals", mine, his, 2e-6)
    mine, his = [], []
    for r in table(run / "detection.csv"):
        d = values(r["run"], r["condition"], r["width"], T.index(float(r["t_rel"])))[1]
        d = d[:, [i for i, f in enumerate(FAULTS) if (f.startswith("adc") or f == "data_line_open" if r["fault"] == "nine" else f == r["fault"])]].mean(axis=1)
        mine += three((Wt @ (tw * d)) / (Wt @ tw))
        his += [float(r[q]) for q in ("tiles", "lo", "hi")]
    close("C detection.csv with its intervals", mine, his, 2e-4)
    prim, i = table(run / "primary.csv"), T.index(e["t_primary"])
    est, p_ = {}, {}
    for r in prim:
        case = r["claim"].split("width of the law, ")[1].split(" minus base")[0]
        name = next(a for a, _, b in cases if b == case)
        v = est[r["id"]] = rate(name, case, "law", i)["network"] - rate(name, "base", "law", i)["network"]
        p_[r["id"]] = max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean())))
    holm, m = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        m = max(m, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = m
    close("C primary.csv: estimates and intervals", [three(est[r["id"]]) for r in prim], [[float(r[c]) for c in ("estimate", "lo", "hi")] for r in prim], 2e-6)
    close("C primary.csv: p values", [[p_[r["id"]], holm[r["id"]]] for r in prim], [[float(r[c]) for c in ("p_at_most", "p_holm")] for r in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
