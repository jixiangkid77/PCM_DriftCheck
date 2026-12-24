#!/usr/bin/env python3
"""Independent check of an E15.1 run, written from experiments/E15.1/E15_1_protocol.md and the plan;
the experiment code of E15.1, E15 and E14 is not used. Network, arrays, statistics and the arithmetic
of the tables are those of the independent checks of E14.1 and E15.

  A  plan, hashed inputs and files of the run
  B  the limits from every development array, against the run and against E15; every decision of some
     arrays of the set fresh
  C  every table from the records, with own intervals for a part of the rows

    python experiments/E15.1/independent/e151_check.py --run results/E15.1/<runstamp>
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
    [str(REPO / "experiments" / n / "independent") for n in ("E14.1", "E15")]
from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E14_config import E14Config  # noqa: E402
import E15_config as plan15  # noqa: E402
import E15_1_config as plan_file  # noqa: E402
import e141_check as base  # noqa: E402
import e15_check as c15  # noqa: E402
from e141_check import bca, line, read_csv, same, ss  # noqa: E402
from e15_check import Chip, at_least, exact_limit, hit, order_quantile, resample, steps, window_pair  # noqa: E402

FAULTS, OFFS, SPR = plan15.FAULTS, plan_file.OFFSETS, plan_file.SPREADS
POS = [plan15.OFFSETS.index(o) for o in OFFS]


def spread(ms, kind):
    """Per group, from the mean squares of the groups."""
    whole = np.full(len(ms), sum(ms) / len(ms))
    return np.sqrt({"array": whole, "group": np.array(ms), "shrunk": (whole + ms) / 2}[kind])


class Device(Chip):
    def renewal(self, t, Xl, Xt, wh, g):
        """E15's renewal; keeps the mean squares per group of the test inferences."""
        seen = []
        after = self.after

        def look(X, ck, sm, k, own):
            u = after(X, ck, sm, k, own)
            seen.append([np.mean(v ** 2, axis=0) for v in u])
            return u
        self.after = look
        k = super().renewal(t, Xl, Xt, wh, g)
        self.after = after
        k["ms"] = np.array(seen[-1])[POS]
        return k


class Fresh:
    """Blocks of the set fresh and their input codes, from an own forward pass."""

    def __init__(self, e, e15, e14, run, draws):
        self.net, self.draws = c15.Net("hwa"), draws
        net = self.net
        dev = [tuple(b) for b in base.choose(net, e14)]
        held = c15.tiles_of(net, e15, e14, True)
        gone = {b[:3] for b in dev + held}
        self.blocks, self.new = [], 0
        for i, n in enumerate(n for n in net.names if n not in ("conv1", "linear") and net.matrix(n).shape[0] >= 128):
            r, c = net.matrix(n).shape
            cb = min(128, c)
            free = [(n, a * 128, b * cb, cb) for a in range(r // 128) for b in range(c // cb) if (n, a * 128, b * cb) not in gone]
            if free:
                j = np.random.default_rng(ss(e.seed_base, 2, i)).choice(len(free), size=min(e14.blocks_per_layer, len(free)), replace=False)
                self.blocks += [free[x] for x in np.sort(j)]
                self.new += len(j)
            else:
                self.blocks += [b for b in held if b[0] == n]
        cal14 = base.image_sets(e14, len(net.y))[0]
        perm = np.random.default_rng(ss(e14.seed_base, 1)).permutation(len(net.y))
        top = {n: [] for n in net.names}
        for i in range(0, len(cal14), 100):
            net.run(net.images(cal14[i:i + 100]), net.digital, lambda n, v: top[n].append((np.abs(v) if n == "conv1" else v).ravel().copy()))
        aq = {n: float(np.quantile(np.concatenate(v), e14.act_quantile, method="higher")) for n, v in top.items()}
        top.clear()
        size, self.x = net.shape_of(cal14), {}
        prep = run / "partial" / "prep_fresh.npz"
        J = np.load(prep) if prep.exists() else None
        off = far = tot = 0
        for key, part, first, (n_run, n_len) in ((4, "Xl", e.first_image, (e15.n_learn + e15.n_test, 1)),
                                                 (7, "Xe", e.first_image + e.n_images, e15.eval_runs)):
            idx, pos = perm[first:first + e.n_images], {}
            for b, blk in enumerate(self.blocks):
                h, w = size[blk[0]]
                st = np.random.default_rng(ss(e.seed_base, key, b)).integers(0, len(idx) * h * w - n_len + 1, (draws * n_run, 1))
                pos[b] = (st + np.arange(n_len)).ravel()
                self.x[(part, b)] = np.zeros((pos[b].size, 128), np.uint8)
            for i in range(0, len(idx), 100):
                def look(n, v):
                    win = None
                    for b, blk in enumerate(self.blocks):
                        if blk[0] == n:
                            h, w = size[n]
                            im = pos[b] // (h * w)
                            sel = np.nonzero((im >= i) & (im < i + 100))[0]
                            if sel.size:
                                win = net.windows(n, v) if win is None else win
                                q = pos[b][sel]
                                val = win[im[sel] - i, :, (q // w) % h, q % w].reshape(sel.size, -1)[:, blk[1]:blk[1] + 128]
                                self.x[(part, b)][sel] = np.round(np.clip(val / aq[n], 0, 1) * 255)
                net.run(net.images(idx[i:i + 100]), net.digital, look)
            if J is not None:                    # the run's own codes, where its job inputs are still there: compared, then used
                for b in range(len(self.blocks)):
                    ref = J[f"{part}{b}"].reshape(-1, 128)
                    d = np.abs(self.x[(part, b)].astype(np.int16) - ref)
                    off, far, tot = off + int((d > 0).sum()), max(far, int(d.max())), tot + d.size
                    self.x[(part, b)] = ref.copy()
        if J is not None:
            line(f"B set fresh: DAC codes of the inputs ({off} differ, by {far} step at most; single precision)", tot,
                 max(0, off - tot // 100_000) + (off if far > 1 else 0))

    of, weights = c15.Inputs.of, c15.Inputs.weights


def limits(inp, run, e15, e14, g_ref, smoke):
    dev = MODELS[e14.model]
    Z = {}
    for b in range(len(inp.blocks)):
        W = inp.weights(b)
        for d in range(inp.draws):
            Xl, Xc = inp.of("Xl", b, d), inp.of("Xc", b, d)
            A = Device(W, Xl[:e15.n_learn], dev, e15, ss(e15.seed_base, 1, 0, b, d), g_ref)
            for ki, trt in enumerate(plan_file.READS):
                g, wh = A.gen[ki], trt == "white"
                k = A.renewal(1.0, Xl[:e15.n_learn], Xl[e15.n_learn:], wh, g)
                cd, ck, _ = A.out(Xc, A.state(1.0, g), wh, g)
                u = A.after(Xc, ck, A.total(cd), k, None)
                for o, p in enumerate(POS):
                    for si, sp in enumerate(SPR):
                        x, y = window_pair((u[p] / spread(k["ms"][o], sp)).astype(np.float32).astype(float))
                        Z.setdefault((ki, si, o, 0), []).append(x.ravel())
                        Z.setdefault((ki, si, o, 1), []).append(y.ravel())
    L = np.load(run / "records" / "limits.npz")["limits"]
    mine = np.zeros(L.shape)
    for i, v in Z.items():
        mine[i] = order_quantile(np.concatenate(v), 0.995)
    same("B limits from every development array", mine, L, 1e-6)
    rows = read_csv(run / "limits.csv")
    same("C limits.csv", [L[plan_file.READS.index(r["read"]), SPR.index(r["spread"]), OFFS.index(r["offset"])] for r in rows],
         [[float(r["running_sum"]), float(r["sum_of_squares"])] for r in rows], 1e-12)
    if smoke:
        return L
    old = sorted((REPO / "results" / "E15").glob("*/limits.csv"))
    ref = [r for r in read_csv([p for p in old if "smoke" not in p.parent.name][-1]) if r["offset"] in OFFS]
    same("R0: limits of the spread array against E15's limits.csv", [L[plan_file.READS.index(r["read"]), 0, OFFS.index(r["offset"])] for r in ref],
         [[float(r["running_sum"]), float(r["sum_of_squares"])] for r in ref], 1e-6)
    return L


def rebuild(b, d, inp, run, L, e, e15, e14, g_ref):
    Z = dict(np.load(run / "records" / f"fresh_{b}.npz"))
    Xl, Xe = inp.of("Xl", b, d), inp.of("Xe", b, d)
    A = Device(inp.weights(b), Xl[:e15.n_learn], MODELS[e14.model], e15, ss(e.seed_base, 1, b, d), g_ref)
    rf = np.random.default_rng(ss(e.seed_base, 3, 1, b, d))
    g, i1, j1 = int(rf.integers(A.K)), int(rf.integers(128)), int(rf.integers(16))
    cells = rf.choice(128 * 16, size=8, replace=False)
    site = (g, i1, j1, cells // 16, cells % 16, (b + d) % 2)
    cnt = {}

    def note(k, a, r, tol):
        a, r = np.asarray(a, float), np.asarray(r, float)
        c = cnt.setdefault(k, [0, 0])
        c[0], c[1] = c[0] + a.size, c[1] + int((np.abs(a - r) > tol * np.maximum(np.abs(a), np.abs(r))).sum())
    for ki, trt in enumerate(plan_file.READS):
        gen, wh = A.gen[ki], trt == "white"
        for ti, t in enumerate(e.t):
            k = A.renewal(max(t / 2, 1.0), Xl[:e15.n_learn], Xl[e15.n_learn:], wh, gen)
            S = A.state(t, gen)
            cd, ck, z = A.out(Xe, S, wh, gen)
            fk, fs, _ = A.broken(Xe, S, wh, z, cd, ck, site)
            h, f = A.after(Xe, ck, A.total(cd), k, None), A.after(Xe, fk, fs, k, g)
            note("mean squares per group", [k["ms"], [np.mean(h[p] ** 2, axis=0) for p in POS]], [Z["ms"][ki, ti, d], Z["ms_use"][ki, ti, d]], 1e-8)
            for ui, (_, on, sp) in enumerate(plan_file.RULES):
                o = OFFS.index(on)
                q = spread(k["ms"][o], sp)
                for part, u, s in (("healthy", h, q), ("faulty", f, q[g])):
                    x, y = window_pair(u[POS[o]] / s)
                    l0, l1 = L[ki, SPR.index(sp), o]
                    note(f"windows, {part} groups", np.maximum(x / l0, np.sqrt(y / l1)), Z[part][ki, ui, ti, d], 1e-5)
    for k, (n, bad) in cnt.items():
        line(f"B fresh block {b} draw {d}: {k}", n, bad)


def tables(run, e, nb, log):
    names, reads, M, tp = [r[0] for r in plan_file.RULES], plan_file.READS, plan_file.MAIN, e.t_primary
    Z = [dict(np.load(run / "records" / f"fresh_{b}.npz")) for b in range(nb)]
    key = lambda r: (r["read"], r["rule"], float(r["t_rel"]))  # noqa: E731
    fpr, nine = {key(r): r for r in read_csv(run / "fpr.csv")}, {key(r): r for r in read_csv(run / "nine.csv")}
    det = {key(r) + (r["fault"],): r for r in read_csv(run / "detection.csv")}
    n_rows = len(names) * len(reads) * len(e.t)
    line("C tables: one row per rule, read treatment, age (and fault)", None, int((len(fpr), len(nine), len(det)) != (n_rows, n_rows, 13 * n_rows)))
    idx = np.random.default_rng(ss(e.seed_base, 11, nb)).integers(0, nb, (e.n_boot, nb))
    cut = lambda v: (v[1:1 + e.n_boot], v[0], v[1 + e.n_boot:])  # noqa: E731
    some = np.random.default_rng(151).random(n_rows) < 0.25
    harm = [f for f in FAULTS if f == "data_line_open" or f[:3] == "adc"]
    est, eg, iv, ig, rate, mean9 = [], [], [], [], {}, {}
    for i, (kk, r) in enumerate(fpr.items()):
        ki, ui, ti = reads.index(kk[0]), names.index(kk[1]), e.t.index(kk[2])
        C = [steps(z["healthy"][ki, ui, ti], "mr") for z in Z]
        H = np.stack([at_least(c, 1001) for c in C])
        F = {f: np.stack([at_least(steps(z["faulty"][ki, ui, ti][..., fi], "mr"), 1001) for z in Z]) for fi, f in enumerate(FAULTS)}
        k, g = exact_limit(H.sum(axis=0)[None], e.alpha_window)
        pg = np.concatenate([(c >= 100).mean(axis=1).ravel() for c in C])
        est += [H[:, 100].sum() / H[:, 0].sum(), (H[:, 100] / H[:, 0]).max(), (pg > 0.1).mean(), k[0], g[0]]
        eg += [float(r[c]) for c in ("window_rate", "window_rate_block_max", "groups_above_10_percent", "k_matched", "g_matched")]
        p = {f: (hit(F[f].sum(axis=0)[None], k, g)[0], F[f][:, 100].sum() / F[f][:, 0].sum()) for f in FAULTS}
        for f in FAULTS:
            est += list(p[f])
            eg += [float(det[kk + (f,)][c]) for c in ("power", "power_t0_limits")]
        est += [np.mean([p[f][x] for f in harm]) for x in (0, 1)]
        eg += [float(nine[kk][c]) for c in ("power", "power_t0_limits")]
        main_row = kk[0] == "state" and kk[2] == tp and kk[1] in (M, "p1_array", "none_shrunk", "rows_shrunk")
        if some[i] or main_row:
            HR = resample(H, idx)
            kb, gb = exact_limit(HR, e.alpha_window)
            rate[kk] = HR[:, 100] / HR[:, 0]
            iv += bca(*cut(rate[kk]))[:2]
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
            mean9[kk] = both[0]
            for x, c in zip(both, ("power", "power_t0_limits")):
                iv += bca(*cut(x))[:2]
                ig += [float(nine[kk][c + s]) for s in ("_lo", "_hi")]
    same("C fpr.csv, detection.csv, nine.csv: every estimate and matched limit", est, eg, 1e-9)
    same("C fpr.csv, detection.csv, nine.csv: intervals of the rows drawn and of the primary claims", iv, ig, 1e-8)
    N = lambda r: mean9[("state", r, tp)]  # noqa: E731
    cl = [rate[("state", M, tp)] - 0.01, N(M) - N("p1_array"), N(M) - N("none_shrunk"), N("rows_shrunk") - N(M)]
    res = [(v[0],) + bca(*cut(v)) for v in cl]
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
    e, e15, e14 = make(plan_file.E151Config, "e15_1"), make(plan15.E15Config, "e15"), make(E14Config, "e14")
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    line("A plan: rules, main rule, reads, sets equal the plan file", None, int(not (
        P["rules"] == j(plan_file.RULES) and P["main"] == plan_file.MAIN and P["reads"] == j(plan_file.READS) and P["sets"] == j(plan_file.SETS))))
    if not P["smoke"]:
        line("A plan: parameters equal the plan files", None, int(any(j(dataclasses.asdict(c())) != P[k] for c, k in (
            (plan_file.E151Config, "e15_1"), (plan15.E15Config, "e15"), (E14Config, "e14"))) or P["draws"] != 8))
    inp = {k: v for k, v in cfg["input_sha256"].items() if not (P["smoke"] and k.endswith(".md"))}
    bad = [k for k, v in inp.items() if not same_version(REPO, k, v)]
    line("A hashed inputs of config.json equal the files or a version of them in the history", len(inp), len(bad), note=", ".join(bad))
    g_ref = E9Config().g_ref
    dev = c15.Inputs(0, e15, e14, run)
    if P["smoke"]:
        fresh = dev
    else:
        fresh = Fresh(e, e15, e14, run, P["draws"])
        seen = {b[:3] for b in dev.blocks} | {b[:3] for b in c15.tiles_of(dev.net, e15, e14, True)}
        again = sorted({b[0] for b in fresh.blocks if b[:3] in seen})
        line(f"A {fresh.new} of {len(fresh.blocks)} blocks on tiles not used before; used tiles only in {', '.join(again)}", len(fresh.blocks),
             sum(b[:3] in seen for b in fresh.blocks) - (len(fresh.blocks) - fresh.new))
    nb = len(fresh.blocks)
    line("A records of every block present", nb, sum(not (run / "records" / f"fresh_{b}.npz").exists() for b in range(nb)))
    L = limits(dev, run, e15, e14, g_ref, P["smoke"])
    for b, d in ([(0, 0), (nb - 1, 1)] if P["smoke"] else [(2, 6), (nb // 2, 0), (nb - 3, 3)]):
        rebuild(b, d, fresh, run, L, e, e15, e14, g_ref)
    log = (REPO / "logs" / "E15.1" / f"E15.1_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    line("A run log: R2 reports equality", 1, 1 - log.count("every record equal: True"))
    tables(run, e, nb, log)
    base.LINES.append(f"R3 independent check: {'PASS' if not base.FAIL else 'FAIL'}")
    print(base.LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E15.1 run {cfg['runstamp']}\n" + "\n".join(base.LINES) + "\n", encoding="utf-8")
    return 0 if not base.FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
