#!/usr/bin/env python3
"""Independent check of an E14.3 run, written from experiments/E14.3/E14_3_protocol.md and the plan;
the experiment code of E14.3, E15.1, E15 and E14 is not used. Network, arrays, statistics and the
arithmetic of the tables are those of the independent checks of E14.1, E15 and E15.1.

  A  plan, hashed inputs and files of the run
  B  input codes of every block; every window decision of some arrays
  C  every table from the records, with own intervals; the load per image from the shapes of the layers

    python experiments/E14.3/independent/e143_check.py --run results/E14.3/<runstamp>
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
import E14_1_config as plan141  # noqa: E402
import E15_config as plan15  # noqa: E402
import E15_1_config as plan151  # noqa: E402
import E14_3_config as plan_file  # noqa: E402
import e141_check as base  # noqa: E402
import e15_check as c15  # noqa: E402
import e151_check as c151  # noqa: E402
from e141_check import bca, line, read_csv, same, ss  # noqa: E402
from e15_check import at_least, exact_limit, hit, resample, steps, window_pair  # noqa: E402

CASES = ("data_line_open",) + tuple(f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1))


class Inputs:
    """The blocks and the codes of their inputs, from an own forward pass."""

    def __init__(self, ids, e, e151, e15, e14, run):
        self.net, self.draws = c15.Net("hwa"), e.draws
        net = self.net
        every = [tuple(b) for b in base.choose(net, e14)]
        self.blocks = {b: every[b] for b in ids}
        cal14 = base.image_sets(e14, len(net.y))[0]
        perm = np.random.default_rng(ss(e14.seed_base, 1)).permutation(len(net.y))
        top = {n: [] for n in net.names}
        for i in range(0, len(cal14), 100):
            net.run(net.images(cal14[i:i + 100]), net.digital, lambda n, v: top[n].append((np.abs(v) if n == "conv1" else v).ravel().copy()))
        aq = {n: float(np.quantile(np.concatenate(v), e14.act_quantile, method="higher")) for n, v in top.items()}
        top.clear()
        self.size, self.x = net.shape_of(cal14), {}
        J = np.load(run / "partial" / "prep.npz") if (run / "partial" / "prep.npz").exists() else None
        off = far = tot = 0
        for key, part, first, (n_run, n_len) in ((4, "Xl", e151.first_image, (e15.n_learn + e15.n_test, 1)),
                                                 (7, "Xe", e151.first_image + e151.n_images, e15.eval_runs)):
            idx, pos = perm[first:first + e151.n_images], {}
            for b, blk in self.blocks.items():
                h, w = self.size[blk[0]]
                st = np.random.default_rng(ss(e.seed_base, key, b)).integers(0, len(idx) * h * w - n_len + 1, (e.draws * n_run, 1))
                pos[b] = (st + np.arange(n_len)).ravel()
                self.x[(part, b)] = np.zeros((pos[b].size, 128), np.uint8)
            for i in range(0, len(idx), 100):
                def look(n, v):
                    win = None
                    for b, blk in self.blocks.items():
                        if blk[0] == n:
                            h, w = self.size[n]
                            im = pos[b] // (h * w)
                            sel = np.nonzero((im >= i) & (im < i + 100))[0]
                            if sel.size:
                                win = net.windows(n, v) if win is None else win
                                q = pos[b][sel]
                                val = win[im[sel] - i, :, (q // w) % h, q % w].reshape(sel.size, -1)[:, blk[1]:blk[1] + 128]
                                self.x[(part, b)][sel] = np.round(np.clip(val / aq[n], 0, 1) * 255)
                net.run(net.images(idx[i:i + 100]), net.digital, look)
            if J is not None:                    # the run's own codes, where its job inputs are still there: compared, then used
                for b in self.blocks:
                    ref = J[f"{part}{b}"].reshape(-1, 128)
                    d = np.abs(self.x[(part, b)].astype(np.int16) - ref)
                    off, far, tot = off + int((d > 0).sum()), max(far, int(d.max())), tot + d.size
                    self.x[(part, b)] = ref.copy()
        if J is not None:
            line(f"B DAC codes of the inputs ({off} differ, by {far} step at most; single precision)", tot, max(0, off - tot // 100_000) + (off if far > 1 else 0))

    of, weights = c15.Inputs.of, c15.Inputs.weights

    def load(self):
        """Group checks and products of one image per layer."""
        out = {}
        for n in self.net.names:
            r, c = self.net.matrix(n).shape
            pos = int(np.prod(self.size[n])) if self.size.get(n) else 1
            out[n] = (-(-r // 128) * -(-c // 16) * pos, r * c * pos)
        return out


def rebuild(b, d, inp, run, L, e, e15, e14, seed141, g_ref):
    Z = dict(np.load(run / "records" / f"block_{b}.npz"))
    Xl, Xe = inp.of("Xl", b, d), inp.of("Xe", b, d)
    A = c151.Device(inp.weights(b), Xl[:e15.n_learn], MODELS[e14.model], e15, ss(e.seed_base, 1, b, d), g_ref)
    rf = np.random.default_rng(ss(seed141, 3, b, 0))                           # E14.1's site of the first draw
    g, i1, j1 = int(rf.integers(A.K)), int(rf.integers(128)), int(rf.integers(16))
    cells = rf.choice(128 * 16, size=8, replace=False)
    site, q0, cnt = (g, i1, j1, cells // 16, cells % 16, b % 2), None, [[0, 0], [0, 0]]
    fi = [plan15.FAULTS.index(f) for f in CASES]
    for ti, t in enumerate(e.t):
        k = A.renewal(max(t / 2, 1.0), Xl[:e15.n_learn], Xl[e15.n_learn:], False, A.gen[0])
        q0 = k["ms"] if q0 is None else q0
        S = A.state(t, A.gen[0])
        cd, ck, z = A.out(Xe, S, False, A.gen[0])
        fk, fs, _ = A.broken(Xe, S, False, z, cd, ck, site)
        h, f = A.after(Xe, ck, A.total(cd), k, None), A.after(Xe, fk, fs, k, g)
        for ui, (_, on, sp, when) in enumerate(plan_file.RULES):
            o = plan151.OFFSETS.index(on)
            q = c151.spread((q0 if when == "t0" else k["ms"])[o], sp)
            for pi, (part, u, s) in enumerate((("healthy", h[c151.POS[o]], q), ("faulty", f[c151.POS[o]][:, fi], q[g]))):
                x, y = window_pair(u / s)
                l0, l1 = L[(sp, on)]
                a, r = np.maximum(x / l0, np.sqrt(y / l1)), Z[part][ui, ti, d]
                cnt[pi][0] += a.size
                cnt[pi][1] += int((np.abs(a - r) > 1e-5 * np.maximum(np.abs(a), np.abs(r))).sum())
    for (n, bad), part in zip(cnt, ("healthy groups", "faulty group")):
        line(f"B block {b} draw {d}: windows, {part}", n, bad)


def tables(run, e, e15, inp, ids, log):
    nb, names = len(ids), [r[0] for r in plan_file.RULES]
    Z = [dict(np.load(run / "records" / f"block_{b}.npz")) for b in ids]
    loss = {(int(r["block"]), r["fault"]): float(r["loss"]) for r in read_csv(REPO / plan_file.SITES)}
    L = np.array([[loss[b, f] for f in CASES] for b in ids])
    W = {"loss": np.array([[max(round(500 * x), 0) for x in r] for r in L]), "harmful": (L > 0.0101).astype(int), "equal": np.ones(L.shape, int)}
    idx = np.random.default_rng(ss(e.seed_base, 11, nb)).integers(0, nb, (e.n_boot, nb))
    cut = lambda v: (v[1:1 + e.n_boot], v[0], v[1 + e.n_boot:])  # noqa: E731
    stage = [inp.blocks[b][0].split(".")[0] for b in ids]
    load = inp.load()
    checks, prods = sum(v[0] for v in load.values()), sum(v[1] for v in load.values())
    est, got, keep = [], [], {}
    cov = {(r["weights"], r["rule"], float(r["t_rel"])): r for r in read_csv(run / "coverage.csv")}
    stg = {(r["stage"], r["rule"], float(r["t_rel"])): r for r in read_csv(run / "stages.csv")}
    img = {(r["rule"], float(r["t_rel"])): r for r in read_csv(run / "per_image.csv")}
    sit = {(int(r["block"]), r["fault"]): r for r in read_csv(run / "sites.csv")}
    n = len(names) * len(e.t)
    line("C tables: number of rows", None, int((len(cov), len(stg), len(img), len(sit)) != (3 * n, n * len(set(stage)), n, nb * 9)))
    for ui, u in enumerate(names):
        for ti, t in enumerate(e.t):
            H = np.stack([at_least(steps(z["healthy"][ui, ti], "mr"), 1001) for z in Z])
            F = np.stack([[at_least(steps(z["faulty"][ui, ti][..., fi], "mr"), 1001) for fi in range(9)] for z in Z])         # blocks x cases x limits
            nw = F[0, 0, 0]
            for i, b in enumerate(ids):
                for fi, f in enumerate(CASES):
                    est.append(F[i, fi, 100] / nw)
                    got.append(float(sit[b, f][f"{u}_t{t:g}"]))
            kb, gb = exact_limit(resample(H, idx), e.alpha_window)
            for w in plan_file.WEIGHTS:
                num = resample((W[w][..., None] * F).sum(axis=1), idx)
                num[num[:, 0] == 0, 0] = 1                          # a replicate without a case of this weight counts as 0
                v, x = hit(num, kb, gb), num[:, 100] / num[:, 0]
                keep[w, u, t], r = v, cov[w, u, t]
                est += [int((W[w] > 0).sum()), x[0], *bca(*cut(x))[:2], v[0], *bca(*cut(v))[:2]]
                got += [float(r[c]) for c in ("cases", "detected_t0_limits", "detected_t0_limits_lo", "detected_t0_limits_hi", "detected", "detected_lo", "detected_hi")]
            rate = {}
            for s in dict.fromkeys(stage):
                sel = [i for i in range(nb) if stage[i] == s]
                rate[s] = H[sel, 100].sum() / H[sel, 0].sum()
                r = stg[s, u, t]
                est += [len(sel), rate[s], F[sel][..., 100].mean() / nw]
                got += [float(r[c]) for c in ("blocks", "healthy_windows_reported", "detected")]
            m = sum(rate.values()) / len(rate)
            per = sum(v[0] / 100 * rate.get(n_.split(".")[0], m) for n_, v in load.items())
            r = img[u, t]
            est += [checks, checks / 100, per, per / checks * 100, per * 8 * 2048, per * 8 * 2048 / prods]
            got += [float(r[c]) for c in ("group_checks_per_image", "windows_per_image", "false_reports_per_image", "share_of_windows",
                                          "products_of_verification", "share_of_the_products_of_the_network")]
    same("C sites.csv, coverage.csv, stages.csv, per_image.csv: every value and interval", est, got, 1e-8)
    M, tp = plan_file.MAIN, e.t_primary
    c = lambda r: keep["loss", r, tp]  # noqa: E731
    cl = [c(M) - c("none_const"), c(M) - c("none_shrunk"), c("rows_shrunk") - c(M), c(M) - keep["equal", M, tp]]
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
    kinds = ((plan_file.E143Config, "e14_3"), (plan151.E151Config, "e15_1"), (plan15.E15Config, "e15"), (plan141.E141Config, "e14_1"), (E14Config, "e14"))
    e, e151, e15, e141, e14 = (cls(**{x: as_tuple(v) for x, v in P[k].items()}) for cls, k in kinds)
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    line("A plan: rules, cases, weights, limits, sites equal the plan file and the protocol", None, int(not (
        P["rules"] == j(plan_file.RULES) and P["main"] == plan_file.MAIN and sorted(P["faults"]) == sorted(CASES) and P["weights"] == j(plan_file.WEIGHTS)
        and P["limits"] == plan_file.LIMITS and P["sites"] == plan_file.SITES)))
    line("A order of the cases", 9, sum(x != y for x, y in zip(P["faults"], CASES)))
    if not P["smoke"]:
        line("A plan: parameters equal the plan files, 70 blocks", None, int(any(j(dataclasses.asdict(c())) != P[k] for c, k in kinds) or P["ids"] != list(range(70))))
    inp = {k: v for k, v in cfg["input_sha256"].items() if not (P["smoke"] and k.endswith(".md"))}
    bad = [k for k, v in inp.items() if not same_version(REPO, k, v)]
    line("A hashed inputs of config.json equal the files or a version of them in the history", len(inp), len(bad), note=", ".join(bad))
    ids = P["ids"]
    line("A records of every block present", len(ids), sum(not (run / "records" / f"block_{b}.npz").exists() for b in ids))
    X = Inputs(ids, e, e151, e15, e14, run)
    L = {(r["spread"], r["offset"]): (float(r["running_sum"]), float(r["sum_of_squares"])) for r in read_csv(REPO / plan_file.LIMITS) if r["read"] == "state"}
    for b, d in ([(ids[0], 0), (ids[-1], 1)] if P["smoke"] else [(3, 5), (9, 0), (33, 7), (64, 2)]):
        rebuild(b, d, X, run, L, e, e15, e14, e141.seed_base, E9Config().g_ref)
    log = (REPO / "logs" / "E14.3" / f"E14.3_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    line("A run log: R2 reports equality", 1, 1 - log.count("every record equal: True"))
    tables(run, e, e15, X, ids, log)
    base.LINES.append(f"R3 independent check: {'PASS' if not base.FAIL else 'FAIL'}")
    print(base.LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E14.3 run {cfg['runstamp']}\n" + "\n".join(base.LINES) + "\n", encoding="utf-8")
    return 0 if not base.FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
