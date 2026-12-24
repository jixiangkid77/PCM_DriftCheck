#!/usr/bin/env python3
"""Independent check of an E14.6 run, written from experiments/E14.6/E14_6_protocol.md and the plan; the experiment code is
not used. Array and faults are those of the check of E14.2.

  A  hashed inputs of the run
  B  values of healthy development arrays
  C  values of two evaluation arrays under every fault and converter model
  D  limits and every table from the records, with intervals and the primary claims

    python experiments/E14.6/independent/e146_check.py --run results/E14.6/<runstamp> [--e17 results/E17/<runstamp>]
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
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / n / "independent") for n in ("E14.2", "E17")]
import e17_check as c17  # noqa: E402
from e17_check import close, draws, line, table  # noqa: E402
import e142_check as c142  # noqa: E402
from e141_check import to_code  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402


class Chip(c142.Chip):
    """E14.2's array of the check; every bit of an input register, and noise on every conversion."""
    rough = 0.0

    def put(self, at):
        self.g, self.i1, self.j1, self.pol, self.cells = at["g"], at["i1"], at["j1"], at["pol"], list(zip(at["i8"], at["j8"]))
        self.j2 = at["j2"]

    def codes(self, X, S):
        """Codes with the present fault and the noise of the conversions."""
        f = self.f
        if f and f[:4] == "dac_":
            w, on = 2 ** int(f[4]), f[6] == "1"
            c = np.round(X[:, self.i1] * 255)
            has = np.floor(c / w) % 2 == 1
            X = X.copy()
            X[:, self.i1] = (c + w * (on & ~has) - w * (has & (not on))) / 255
            self.f = None
        if not self.rough:
            r = self.out(X, S, False, None)[:2]
        else:                                                                 # the noise enters before the conversion
            n = self.rough * self.q * self.z.standard_normal((len(X), self.C + self.K))
            keep, seen = c142.to_code, []

            def noisy(v, step, bits):
                seen.append(1)
                return to_code(v + (n[:, :self.C] if len(seen) == 1 else n[:, self.C:]), step, bits)
            c142.to_code = noisy
            r = self.out(X, S, False, None)[:2]
            c142.to_code = keep
        self.f = f
        return r

    def five(self, Xt, S, seq, ref):
        self.z = np.random.default_rng(seq)
        W, C = 0.95 * np.hstack([self.W, np.clip(self.W.reshape(128, -1, 16).mean(axis=2), -1, 1)]), self.C
        h = self.kap / (self.q * np.abs(self.codes(self.p[None], S[0])[0]).sum())
        val = lambda X, s: h * self.q * np.hstack([a / b for a, b in zip(self.codes(X, s), (1, 4))])  # noqa: E731
        e2 = np.mean((val(Xt, S[1]) - Xt @ W) ** 2, axis=0)
        D = val(np.identity(128), S[2]) - W
        rest = self.codes(np.zeros((16, 128)), S[2])[0].mean(axis=0)
        s0 = math.sqrt(np.mean(D[:, :C] ** 2))
        gain, err, zero = [], [], [0.0]
        for d, w in zip(D[:, :C], W[:, :C]):
            ww = float(w @ w)
            if ww == 0:
                gain.append(0.0)
                err.append(1e-3)
                continue
            g = float(d @ w) / ww
            gain.append(g)
            err.append(max(math.sqrt(np.sum((d - g * w) ** 2 * w ** 2)) / ww, 1e-3))
            zero.append(abs(float(rest @ w)) / math.sqrt(ww))
        row = np.max(np.abs(np.array(gain) - np.median(gain)) / err)
        mine = (e2 + np.where(np.arange(len(e2)) < C, e2[:C].mean(), e2[C:].mean())) / 2
        return [row, np.abs(D).max() / s0, math.sqrt(np.mean(D ** 2, axis=0).max()) / s0, max(zero), np.nan if ref is None else math.sqrt(np.max(e2 / ref))], mine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e14_6"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    s17, nl, seed, T = p17["e17"]["seed_base"], p17["e15"]["n_learn"], e["seed_base"], e["t"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J, J17 = (json.loads((r / "partial" / "blocks.json").read_text(encoding="utf-8")) for r in (run, r17))
    part, dev, use = J["part"], J["blocks"]["dev"], J["blocks"][J["part"]]
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    model = c142.MODELS[c142.E14Config().model]

    def array(b, k, kind, n, d):
        W = net.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
        A = Chip(W, des[f"{kind}{n}"] / 255.0, model, c142.plan15.E15Config(), c17.ss(seed, 1, k, n, d), c142.E9Config().g_ref)
        A.W, A.seen = W, []
        return A
    cases = ["none"] + P["faults"]
    # B
    for b in (0, len(dev) - 1):
        n, d, rec = J17["blocks"]["dev"].index(dev[b]), e["dev_draws"] - 1, np.load(run / "records" / f"dev_{b}.npz")["stats"]
        Xt = np.load(r17 / "partial" / f"dev_{d % min(e['dev_draws'], p17['e17']['dev_chips'])}.npz")[f"store_0_{n}"][nl:] / 255.0
        A, ref, mine = array(dev[b], 0, "dev", n, d), None, []
        for i, t in enumerate(T):
            gen = np.random.default_rng(c17.ss(seed, 2, 0, n, d, i))
            v, m = A.five(Xt, [A.state(t, gen) for _ in range(3)], c17.ss(seed, 3, 0, n, d, i), ref)
            ref = m if ref is None else ref
            mine.append(v)
        mine[0][4] = 0.0
        close(f"B development tile {b}, array {d}: five values at every age", np.array(mine), np.nan_to_num(rec[0, :, d, 0]), 2e-5)
    # C
    ages = p17["e17"]["t"]
    for b, c in ((0, 0), (len(use) - 1, e["chips"] - 1)):
        n, rec = J17["blocks"][part].index(use[b]), np.load(run / "records" / f"tile_{b}.npz")["stats"]
        U, A = np.load(r17 / "partial" / f"{part}_{c}.npz"), array(use[b], 1, part, n, c)
        at = c17.site(s17, n, c, 128, use[b][3] // 16)
        A.put(at)
        for ai, (arm, rough) in enumerate(P["converters"]):
            mine, ref, A.rough = [], None, rough
            for i, t in enumerate(T):
                Xt = U[f"store_{0 if part == 'dev' else ages.index(t)}_{n}"][nl:] / 255.0
                gen = np.random.default_rng(c17.ss(seed, 2, 1, n, c, i))
                S = [A.state(t, gen) for _ in range(3)]
                for f in cases:
                    A.f = None if f == "none" else f
                    v, m = A.five(Xt, S, c17.ss(seed, 3, 1, n, c, i), ref if i else None)
                    ref = m if ref is None else ref
                    mine.append(v)
            close(f"C tile {b}, chip {c}, {arm}: five values, {len(cases)} cases at {len(T)} ages", np.nan_to_num(np.array(mine).reshape(len(T), len(cases), 5)),
                  np.nan_to_num(rec[ai, :, c]), 2e-5)
    # D
    names, sd, su, L = P["values"], [b[0].split(".")[0] for b in dev], [b[0].split(".")[0] for b in use], {}
    top = lambda v, q: np.sort(v)[math.ceil(round(q * len(v), 9)) - 1]  # noqa: E731
    for s in dict.fromkeys(sd):
        D = np.concatenate([np.load(run / "records" / f"dev_{b}.npz")["stats"][0, :, :, 0] for b in range(len(dev)) if sd[b] == s], axis=1).astype(float)
        for i in range(len(T)):
            L[s, i] = [top(D[i, :, j], 1 - e["alpha"] / 3) for j in range(3)] + [e["zero_limit"], top(D[i, :, 4], 1 - e["alpha"]) if i else np.inf]
    rows = table(run / "limits.csv")
    fin = lambda x: np.where(np.isinf(x), -1.0, x)  # noqa: E731
    close("D limits.csv", fin(np.array([L[r["stage"], T.index(float(r["t_rel"]))] for r in rows])), fin(np.array([[float(r[n]) for n in names] for r in rows])))
    Z = [np.load(run / "records" / f"tile_{b}.npz")["stats"] for b in range(len(use))]
    layer = [b[0] for b in use]
    tw, Wt = np.array([J["tiles"][x] / layer.count(x) for x in layer]), draws(su, e["n_boot"], seed, 11, 0)
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    stages = [s for s in c17.STAGES if s in su]
    V = {}

    def share(f, arm, i, name):
        k = (f, arm, i, name)
        if k not in V:
            js, ai = [names.index(x) for x in P["compared"].get(name, [name])], [a[0] for a in P["converters"]].index(arm)
            V[k] = np.array([np.mean([any(z[ai, i, c, cases.index(f), j] > L[s, i][j] for j in js) for c in range(e["chips"])]) for z, s in zip(Z, su)])
        return V[k]
    net_ = lambda x: (Wt @ (tw * x)) / (Wt @ tw)  # noqa: E731
    for file in ("healthy", "detection"):
        mine, old = [], []
        for r in table(run / f"{file}.csv"):
            x = share(r.get("fault", "none"), r["converters"], T.index(float(r["t_rel"])), r["compared"])
            mine += three(net_(x)) + [np.mean([y for y, z in zip(x, su) if z == s]) for s in stages]
            old += [float(r[k]) for k in ["arrays", "lo", "hi"] + stages]
        close(f"D {file}.csv with its intervals", mine, old, 1e-8)
    i, prim, est, p_, B = T.index(e["t_primary"]), table(run / "primary.csv"), {}, {}, e["n_boot"]
    for r in prim:
        f = r["claim"].split(",")[0]
        x = share(f, "ideal", i, "rows") - share(f, "ideal", i, "weights") if "minus weights" in r["claim"] else \
            share("none", "ideal", i, "rows") - e["alpha"] if f.startswith("arrays") else share(f, "noise_1", i, "rows") - share(f, "ideal", i, "rows")
        est[r["id"]] = v = net_(x)
        p_[r["id"]] = max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean())))
    holm, m = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        m = max(m, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = m
    close("D primary.csv: estimates, intervals, p values", np.concatenate([three(est[r["id"]]) + [p_[r["id"]], holm[r["id"]]] for r in prim]),
          np.concatenate([[float(r[c]) for c in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for r in prim]), 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
