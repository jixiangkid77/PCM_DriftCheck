#!/usr/bin/env python3
"""Independent check of an E12.8 run, written from experiments/E12.8/E12_8_protocol.md and the plan; the experiment code is not
used. Arrays, renewals, faults and test reads are those of the checks of E17, E12.3, E12.4 and E12.6.

  A  hashed inputs of the run, its plan; limits of the policies from the development records of E17; limits.csv, the factors
     for equal shares, from the healthy windows of E17.2
  B  twelve arrays (--arrays for more or fewer), the polarities in turn: reports without a fault; first report, catch and verifications of
     every fault under every policy and age
  C  every tile against the records of E12.7: `band`, `half` and `tests`, and the reports of `sums` without a fault, which are the
     window sums of `band`; first report, catch and count fit together
  D  found.csv and cost.csv from the records, with intervals
  E  primary.csv

    python experiments/E12.8/independent/e128_check.py --run results/E12.8/<runstamp> [--arrays 12]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / n / "independent") for n in ("E17", "E12.3", "E12.4", "E12.6")]
import e17_check as c17  # noqa: E402
from e17_check import M, close, draws, line, ss, table  # noqa: E402
from e123_check import World  # noqa: E402
from e124_check import groups, reports  # noqa: E402
from e126_check import Noisy, broken  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

REFS, LATE, NOT, NONE = (85, -86), 1e12, 2e12, 3e12                           # codes of the test reads; numbers for the words of the tables
POLICIES = ["constant", "sums", "constant_equal", "sums_equal", "band", "half", "tests"]
PLAN = {"t": [1.0, 1e2, 1e4, 1e6], "alpha_equal": 0.01, "horizon": [100, 1000, 7000], "quantiles": [0.5, 0.9], "t_primary": 1e4, "n_boot": 1000, "level": 0.95}


def cell(x):
    """A value of a table; a text without a finite value agrees with nothing."""
    words = {">7000": LATE, "not caught": NOT, "": NONE}
    return words[x] if x in words else float(x) if math.isfinite(float(x)) else -LATE


def ends(v, level, whole=False):
    """Estimate and percentile interval, between two replicates interpolated, or the nearer one of the two (whole: times, which can
    be later than any). Replicates without a value (no such fault) are left out."""
    x, out = np.sort(v[1:][~np.isnan(v[1:])]), [v[0]]
    for q in ((1 - level) / 2, (1 + level) / 2):
        h = q * (x.size - 1)
        out.append(np.nan if not x.size else x[round(h)] if whole else x[math.floor(h)] + (h - math.floor(h)) * (x[math.ceil(h)] - x[math.floor(h)]))
    return [NONE if np.isnan(y) else float(y) for y in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arrays", type=int, default=12, help="arrays rebuilt in B, spread over the tiles")
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e12_8"]
    D = {k: REPO / "results" / k / v for k, v in P["runs"].items()}
    p17, p172, p123, p126, p127 = (json.loads((D[k] / "config.json").read_text(encoding="utf-8"))["plan"] for k in ("E17", "E17.2", "E12.3", "E12.6", "E12.7"))
    J = json.loads((D["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu, ids, T, pol, faults = J["blocks"]["dev"], J["blocks"]["use"], P["tiles"], e["t"], P["policies"], P["faults"]
    # A
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
        line("A plan: tiles, ages, horizons, quantiles, replicates", 1 + len(PLAN), (ids != list(range(len(bu)))) + sum(e[k] != v for k, v in PLAN.items()))
    line("A plan: policies, faults and the costly pair", 3, (pol != POLICIES) + (faults != p127["faults"]) + (P["costly"] != ["adc_7_0", "adc_6_1"]))
    main_arm, names = p17["main"][0], [r[0] for r in p17["rules"]]
    arm, corr = [a[0] for a in p17["arms"]].index(main_arm), {a[0]: a[2] for a in p17["arms"]}[main_arm]
    sd, su = [b[0].split(".")[0] for b in bd], np.array([bu[b][0].split(".")[0] for b in ids])
    stages = [s for s in c17.STAGES if s in su]
    cal = [np.load(D["E17"] / "records" / f"cal_{b}.npz")["cal"][arm] for b in range(len(bd))]
    top = lambda v, a: float(np.sort(v, axis=None)[math.ceil(round((1 - a) * v.size, 7)) - 1])  # noqa: E731
    lim, old = {}, []
    l17 = {(r["rule"], r["stage"]): r for r in table(D["E17"] / "limits.csv") if (r["arm"], r["limits"]) == (main_arm, "stage")}
    l27 = {r["stage"]: r for r in table(D["E12.7"] / "limits.csv") if r["limits"] == "half"}
    for s in stages:
        for name, rule, part in (("constant", "none_shrunk", 1), ("sums", "p1_shrunk", 1), ("half", "p1_shrunk", 2)):
            v = np.concatenate([cal[b][names.index(rule)].reshape(-1, 3) for b in range(len(bd)) if sd[b] == s])
            lim[name, s] = [top(v[:, m], a / part) for m, a in enumerate((0.005, 0.005, 0.001))]
            old += [float(l27[s][c]) for c in ("sum", "squares", "one")] if part == 2 else [float(l17[rule, s][c]) for c in ("running_sum", "sum_of_squares", "one_inference")]
    close("A limits per stage: constant, sums, half", [x for v in lim.values() for x in v], old, 1e-6)
    # the factor belongs to the width: the limit of the running sum takes it once, that of the sum of squares twice
    t172, over, mine, old = p172["e17_2"]["t"], {}, [], []
    H = [dict(np.load(D["E17.2"] / "records" / f"tile_{b}.npz")) for b in range(len(bu))]
    F = {(r["stage"], r["policy"], float(r["t_rel"])): float(r["factor"]) for r in table(run / "limits.csv")}
    for s, (o, p), t in ((s, x, t) for s in stages for x in enumerate(("constant", "sums")) for t in T):
        v, i = [], t172.index(t)
        for b, z in enumerate(H):
            if bu[b][0].split(".")[0] == s:
                law, x = z["rho"][1, 1, i][:, None, None] if o else 1.0, z["healthy"][o, i].astype(float)
                v.append(np.maximum(x[..., 0] / law / lim[p, s][0], np.sqrt(x[..., 1] / lim[p, s][1]) / law))
        over[p, s, t] = top(np.concatenate(v), e["alpha_equal"])
        mine, old = mine + [over[p, s, t]], old + [F.pop((s, p, t), -1.0)]
    del H
    close("A limits.csv: factors for equal shares, every stage and age", mine + [0], old + [len(F)], 1e-6)
    # statistic and width, limits, factor for equal shares, third limit in use
    rules = {"constant": ("none", "constant", False, False), "sums": ("p1", "sums", False, False), "constant_equal": ("none", "constant", True, False),
             "sums_equal": ("p1", "sums", True, False), "band": ("p1", "sums", False, True), "half": ("p1", "half", False, True)}
    ta, tb = {r["stage"]: r for r in table(D["E12.3"] / "tolerances.csv")}, {r["stage"]: r for r in table(D["E12.6"] / "limits.csv") if float(r["noise"]) == 0}
    R = [dict(np.load(run / "records" / f"tile_{b}.npz")) for b in ids]
    net, des, s17, nl, c3, T17 = c17.Net(), np.load(D["E17"] / "partial" / "design.npz"), p17["e17"]["seed_base"], p17["e15"]["n_learn"], p123["e12_3"], p17["e17"]["t"]
    last = e["horizon"][-1]
    N, nv, chips = p17["e15"]["eval_runs"][0] * p17["e15"]["eval_runs"][1], p127["e12_7"]["n_verify"], R[0]["reports"].shape[1]
    own = lambda v: np.sqrt((v + v.mean()) / 2)  # noqa: E731
    # B
    nb = {k: [0, 0] for k in ("reports", "first", "caught", "verified")}
    for m, b in enumerate(ids[int(x)] for x in np.linspace(0, len(ids) - 1, a_.arrays).round()):
        d = [x for x in range(chips) if (b + x) % 2 == m % 2][(m + m // 2) % (chips // 2)]
        W, U, F = World(net, des, bu, "use", b, d, s17), np.load(D["E17"] / "partial" / f"use_{d}.npz"), R[ids.index(b)]
        A, st, g, first = W.A, W.st, W.fp["g"], None
        A.__class__ = Noisy
        r0 = ss(c3["seed_base"], 4, b, d)
        r0.integers(0, c3["period_check"], A.K), r0.integers(0, c3["period_probe"]), [r0.integers(0, w) for w in c3["bit_windows"]]
        onset, step = int(r0.integers(0, 1000)), 16
        reads = np.arange(int(ss(p126["e12_6"]["seed_base"], 5, b, d, 3 * step).integers(step)), N, step)
        for i, t in enumerate(T):
            i17, rng = T17.index(t), ss(c3["seed_base"], 3, b, d, c3["t"].index(t) if t in c3["t"] else len(c3["t"]))
            Xs, X = U[f"store_{i17}_{b}"] / 255.0, U[f"use_{i17}_{b}"] / 255.0
            k = W.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], rng, corr)
            S = A.state(t, rng.standard_normal((2,) + A.gp.shape))
            first = first or {o: own(k["ms"][o]) for o in ("none", "p1")}
            law = float(np.load(D["E17.2"] / "records" / f"law_{b}.npz")["rho17"][arm][1, 1, p172["e17_2"]["t"].index(t), d])
            width = {"none": first["none"], "p1": first["p1"] * law}

            def see(f):
                """Statistics, squared errors, and which of the three test reads tell, with the fault f."""
                cd, ck = A.with_fault(X, S, f, W.fp, 0.0)
                y, y0, j = A.with_fault(A.p[None], S, f, W.fp, 0.0)[0][0].astype(float), k["y"], g * M + W.fp["j1"]
                tell = [(np.abs(y - (y @ y0) / (y0 @ y0) * y0) / np.abs(y0).mean()).reshape(A.K, M).max(axis=1) > float(tb[st][f"spread_{3 * step}_{t:g}"])]
                for ref in REFS:
                    c = np.full(A.C, ref)
                    c[j] = broken(c[j:j + 1], f)[0] if f else ref
                    tell.append((np.abs(c - ref) > 4).reshape(A.K, M).any(axis=1))
                return {o: A.z(o, X, *A.parts(cd, ck), k, slice(None)) / w for o, w in width.items()}, W.err(X, cd, ck, k["kap"]) ** 2, np.array(tell)

            def play(v, h, gg, on):
                """Per policy the reports of a group as (inference, inferences recomputed after it)."""
                z, r = {o: np.where(on, v[0][o][:, gg], h[0][o][:, gg]) for o in width}, {}
                for p, (o, l_, equal, one) in rules.items():
                    a = over[l_, st, t] if equal else 1.0  # noqa: B023
                    r[p] = [(j, nv) for j in reports(z[o], (a * lim[l_, st][0], a * a * lim[l_, st][1]))] + [(int(j), 0) for j in np.nonzero(np.abs(z[o]) > lim[l_, st][2])[0] if one]
                r["tests"] = [(int(j), nv) for q, j in enumerate(reads) if (v if on[j] else h)[2][q % 3, gg]]
                return [r[p] for p in pol]
            h, cols, er = see(""), groups(A)[g], k["e"][groups(A)[g]]
            mine = np.array([[len(r) for r in play(h, h, gg, np.ones(N, bool))] for gg in range(A.K)]).T
            nb["reports"] = [nb["reports"][0] + mine.size, nb["reports"][1] + int((mine != F["reports"][i, d]).sum())]
            for fi, f in enumerate(faults):
                v, on = see(f), np.arange(N) >= onset
                E = np.where(on[:, None], v[1][:, cols], h[1][:, cols])

                def fails(j, w):
                    a = min(j + 1, N - nv)
                    return bool((np.sqrt(E[a:a + nv].mean(axis=0) if w else E[j]) > float(ta[st]["many" if w else "one"]) * er).any())  # noqa: B023
                for p, r in enumerate(play(v, h, g, on)):
                    r = [x for x in r if x[0] >= onset]
                    # in the order in which the verifications end, of two at the same inference the earlier report first
                    end = [(j + w - onset, fails(j, w)) for j, w in sorted(r, key=lambda x: (x[0] + x[1], x[0]))]
                    n = next((m for m, x in enumerate(end) if x[1]), None)
                    c = -1 if n is None else end[n][0]
                    mine = min(j for j, _ in r) - onset if r else -1, c, n + 1 if 0 <= c <= last else sum(x[0] <= last for x in end)
                    for q, x in zip(("first", "caught", "verified"), mine):
                        nb[q] = [nb[q][0] + 1, nb[q][1] + int(x != F[q][i, d, fi, p])]
    for q, what in (("reports", "reports without a fault"), ("first", "time of the first report"), ("caught", "time of the catch"), ("verified", "verifications until the catch")):
        line(f"B {what}: every policy and age for {a_.arrays} arrays", *nb[q])
    # C
    nc, i7 = {"reports without a fault": [0, 0], "time of the catch": [0, 0]}, [p127["e12_7"]["t"].index(t) for t in T]
    fit = [0, 0]
    for b, z in zip(ids, R):
        o = np.load(D["E12.7"] / "records" / f"tile_{b}.npz")
        for p in ("band", "half", "tests"):
            q, q7 = pol.index(p), p127["policies"].index(p)
            for what, x, y in (("reports without a fault", z["reports"][:, :, q], o["reports"][i7][:, :chips, q7].sum(axis=-1)), ("time of the catch", z["caught"][..., q], o["t_caught"][i7][:, :chips, :, q7])):
                nc[what] = [nc[what][0] + x.size, nc[what][1] + int((x != y).sum())]
        x, y = z["reports"][:, :, pol.index("sums")], o["reports"][i7][:, :chips, p127["policies"].index("band"), :, 0]
        nc["reports without a fault"] = [nc["reports without a fault"][0] + x.size, nc["reports without a fault"][1] + int((x != y).sum())]
        f, c, n = z["first"], z["caught"], z["verified"]
        single = np.array([p in rules and rules[p][3] for p in pol])           # a report of the third limit ends at once, every other one after 8
        yes = (c >= 0) & (c <= last)
        fit = [fit[0] + f.size, fit[1] + int((((f < 0) & ((n != 0) | (c >= 0))) | ((f >= 0) & (f <= last - nv) & (n == 0)) | (yes & ((n < 1) | (c < f) | ((n == 1) & np.where(single, c > f + nv, c != f + nv))))).sum())]
    for what, v in nc.items():
        line(f"C {what}: {len(ids)} tiles equal E12.7", *v)
    line("C first report, catch and number of verifications of every fault fit together", *fit)
    # D
    layer, B, lev, seen = [bu[b][0] for b in ids], e["n_boot"], e["level"], {}
    net.run(net.x(np.arange(1)), net.plain(lambda n, x: seen.setdefault(n, net.cols(n, x)[1:])))
    pos = np.array([seen[n][0] * seen[n][1] for n in layer])                   # output positions of the layer per image
    parts = math.lcm(*(layer.count(n) for n in layer))
    tw = np.array([J["tiles"][n] * parts // layer.count(n) for n in layer])    # whole numbers, so that a sum meets a share exactly
    Wb = draws(list(su), B, e["seed_base"], 11, 0)
    Wt, chk = Wb * tw, {s: float(J["checks"][s]) for s in stages}
    tiled = lambda v: (Wt @ v) / Wt.sum(axis=1)  # noqa: E731
    get = lambda key, i, fs, p: np.array([z[key][i][:, [faults.index(f) for f in fs], pol.index(p)] for z in R]).reshape(len(ids), -1).astype(float)  # noqa: E731
    member = lambda f: P["costly"] if f == "costly" else [f]  # noqa: E731
    share = lambda i, f, p, h: tiled((lambda x: ((x >= 0) & (x <= h)).mean(axis=1))(get("caught", i, member(f), p)))  # noqa: E731
    alike = lambda v, s: (Wb[:, su == s] @ v[su == s]) / Wb[:, su == s].sum(axis=1)  # noqa: E731

    def cost(i, p, part="network"):
        """Reports per group and 1000 inferences: tiles alike within a stage, stages by their group checks per image."""
        v = np.array([z["reports"][i, :, pol.index(p)].mean() for z in R]) / N * 1000
        return alike(v, part) if part != "network" else sum(chk[s] * alike(v, s) for s in stages) / sum(chk.values())

    def reach(x, q):
        """Smallest value whose cumulative weight reaches the share q, per replicate; x: tiles x chips."""
        k, q = np.argsort(x, axis=None, kind="stable"), Fraction(str(q))
        c = np.cumsum(Wt[:, k // x.shape[1]], axis=1)
        return x.ravel()[k][(c * q.denominator >= q.numerator * c[:, -1:]).argmax(axis=1)]
    F, C, both = table(run / "found.csv"), table(run / "cost.csv"), {k: [[], []] for k in ("shares", "times", "counts", "means", "cost")}
    want, wanted = {(f, p, t) for f in [*faults, "costly"] for p in pol for t in T}, {(p, t, s) for p in pol for t in T for s in ["network", *stages]}
    line("D found.csv and cost.csv: one row for every fault or part, policy and age", len(want) + len(wanted),
         len(want ^ {(r["fault"], r["policy"], float(r["t_rel"])) for r in F}) + len(wanted ^ {(r["policy"], float(r["t_rel"]), r["part"]) for r in C}) + abs(len(F) - len(want)) + abs(len(C) - len(wanted)))

    def add(kind, r, col, v):
        both[kind][0].extend(ends(v, lev, kind == "times"))
        both[kind][1].extend(cell(r[col + x]) for x in ("", "_lo", "_hi"))
    for r in F:
        i, f, p, pair = T.index(float(r["t_rel"])), r["fault"], r["policy"], r["fault"] == "costly"
        c, fr, n = (get(key, i, member(f), p) for key in ("caught", "first", "verified"))
        for h in e["horizon"]:
            add("shares", r, f"caught_{h}", share(i, f, p, h))
        yes, nothing = (c >= 0) & (c <= last), np.full(B + 1, np.nan)
        for q in e["quantiles"]:
            for name, x in (("inferences", np.where(yes, c, LATE)), ("images", np.where(yes, c / pos[:, None], LATE)), ("first_report", np.where((fr >= 0) & (fr <= last), fr, LATE))):
                add("times", r, f"{name}_{round(100 * q)}", nothing if pair else reach(x, q))
            both["counts"][0].append(NONE if pair else reach(np.where(yes, n, NOT), q)[0])
            both["counts"][1].append(cell(r[f"verifications_{round(100 * q)}"]))
        with np.errstate(invalid="ignore"):
            for name, x in (("if_caught", yes), ("if_not", ~yes)):
                add("means", r, f"verifications_{name}", nothing if pair else (Wt @ (n * x).sum(axis=1)) / (Wt @ x.sum(axis=1)))
        both["counts"][0].extend([c.size, NONE if pair else n.max()])
        both["counts"][1].extend([cell(r["arrays"]), cell(r["most_verifications"])])
    for r in C:
        add("cost", r, "verifications_per_group_and_1000", cost(T.index(float(r["t_rel"])), r["policy"], r["part"]))
        both["cost"][0].append(1000 / 16 if r["policy"] == "tests" else 0)
        both["cost"][1].append(cell(r["test_reads_per_1000"]))
    for kind, what in (("shares", "found.csv: shares caught, with intervals"), ("times", "found.csv: quantiles of the times, with intervals"), ("counts", "found.csv: arrays, quantiles and largest number of verifications"),
                       ("means", "found.csv: mean verifications, caught and not caught, with intervals"), ("cost", "cost.csv, every part, with intervals")):
        close(f"D {what}", *both[kind], 1e-8)
    # E
    i, prim = T.index(e["t_primary"]), table(run / "primary.csv")
    est = {"P1": share(i, "costly", "sums_equal", 100) - share(i, "costly", "constant_equal", 100),
           "P2": share(i, "data_line_open", "sums_equal", 1000) - share(i, "data_line_open", "constant_equal", 1000),
           "P3": share(i, "costly", "sums", 100) - share(i, "costly", "tests", 100), "P4": cost(i, "sums") - cost(i, "constant")}
    est = {q: np.round(v, 9) for q, v in est.items()}
    p_ = {q: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for q, v in est.items()}
    holm, m = {}, 0.0
    for j, q in enumerate(sorted(p_, key=lambda q: p_[q])):
        m = max(m, min(1.0, p_[q] * (len(p_) - j)))
        holm[q] = m
    line("E primary.csv: the four claims", 4, 4 - sum(r["id"] == q for r, q in zip(prim, est)) + abs(len(prim) - 4))
    close("E primary.csv: estimates, intervals, p values", [ends(est[r["id"]], lev) + [p_[r["id"]], holm[r["id"]]] for r in prim],
          [[cell(r[x]) for x in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for r in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return int(bool(c17.BAD))


if __name__ == "__main__":
    sys.exit(main())
