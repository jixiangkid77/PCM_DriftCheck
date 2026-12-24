#!/usr/bin/env python3
"""Independent check of an E12.2 run, written from experiments/E12.2/E12_2_protocol.md and the plan;
the experiment code of E12.2, E14.2, E15.1, E15 and E14 is not used. Network, inputs, arrays with
faults and the arithmetic of the tables are those of the independent checks of E14.1, E14.2, E15 and
E15.1.

  A  plan, hashed inputs and files of the run
  B  the tolerances from every development array; for some arrays every report, verification and first
     confirmation of every policy, inference by inference, for every fault and burst
  C  every table from the records, with own intervals

    python experiments/E12.2/independent/e122_check.py --run results/E12.2/<runstamp>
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
    [str(REPO / "experiments" / n / "independent") for n in ("E14.1", "E14.2", "E15", "E15.1")]
from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E14_config import E14Config  # noqa: E402
import E14_2_config as plan142  # noqa: E402
import E15_config as plan15  # noqa: E402
import E15_1_config as plan151  # noqa: E402
import E12_2_config as plan_file  # noqa: E402
import e141_check as base  # noqa: E402
import e142_check as c142  # noqa: E402
import e15_check as c15  # noqa: E402
import e151_check as c151  # noqa: E402
from e141_check import bca, line, read_csv, same, ss  # noqa: E402
from e15_check import order_quantile  # noqa: E402

POL, FAULTS, OFFS, POS = plan_file.POLICIES, plan_file.FAULTS, plan151.OFFSETS, c151.POS
BIT = (7, 6, 5, 4)


class Chip(c142.Chip):
    def errors(self, X, cd, ck, kap):
        """Compensated outputs minus the products of the stored weights, data then checksum columns."""
        return np.hstack([kap * self.q * cd - X @ (0.95 * self.W), kap * self.q / 4 * ck - X @ self.U])

    def refresh(self, t, Xl, Xt, g):
        k, states = self.renew(t, Xl, Xt, g)
        cd, ck, _ = self.out(Xt, states[1], False, None)
        e2 = (self.errors(Xt, cd, ck, k["kap"]) ** 2).mean(axis=0)
        n = self.C
        k["e"] = np.sqrt(np.concatenate([(e2[:n] + e2[:n].sum() / n) / 2, (e2[n:] + e2[n:].sum() / self.K) / 2]))
        k["ones"] = np.array([np.mean(np.where(cd < 0, cd + 256, cd) // 2 ** b % 2, axis=0) for b in BIT])
        return k


def in_group(v, K):
    """Largest entry of each row over the 17 columns of every group."""
    return np.stack([np.maximum(v[:, 16 * g:16 * g + 16].max(axis=1), v[:, 16 * K + g]) for g in range(K)], axis=1)


def flat_bits(cd, w):
    """Windows x bits x columns: whether a bit kept one value."""
    u = np.where(cd < 0, cd + 256, cd)
    out = []
    for i in range(0, len(u) - w + 1, w):
        part = u[i:i + w]
        out.append([(part // 2 ** b % 2).sum(axis=0) % w == 0 for b in BIT])
    return np.array(out)


def tolerances(inp, run, e, e15, dev, g_ref):
    one, many, bits, n1, n8 = [], [], [], 0, 0
    for b in range(len(inp.blocks)):
        W = inp.weights(b)
        for d in range(inp.draws):
            X, Xc = inp.of("Xl", b, d), inp.of("Xc", b, d)
            A = Chip(W, X[:e15.n_learn], dev, e15, ss(e.seed_base, 2, b, d), g_ref)
            A.W = W
            for t in e.t[1:]:
                k = A.refresh(t / 2, X[:e15.n_learn], X[e15.n_learn:], A.gen[0])
                A.seen = []
                cd, ck, _ = A.out(Xc, A.state(t, A.gen[0]), False, None)
                r = A.errors(Xc, cd, ck, k["kap"]) / k["e"]
                v = in_group(np.abs(r), A.K).ravel()
                m = in_group(np.array([np.sqrt((r[i:i + e.n_verify] ** 2).mean(axis=0)) for i in range(0, len(r), e.n_verify)]), A.K).ravel()
                n1, n8 = n1 + v.size, n8 + m.size
                one.append(np.sort(v)[-(v.size // 8):])
                many.append(np.sort(m)[-(m.size // 8):])
                rare = np.minimum(k["ones"], 1 - k["ones"])
                bits += [np.where(f, rare, -1).max() for f in flat_bits(cd, e.bit_window)]
    v, m = np.sort(np.concatenate(one))[::-1], np.sort(np.concatenate(many))[::-1]
    mine = [v[int(e.alpha_check * n1)], m[int(e.alpha_verify * n8)], order_quantile(bits, 1 - e.alpha_bits)]
    got = [float(r["value"]) for r in read_csv(run / "tolerances.csv")]
    same("B tolerances from every development array", mine, got, 1e-8)
    return got


def walk(z, lim, w=100):
    """First inference of every window at which the running sum or the sum of squares passes."""
    out = []
    for a in range(0, len(z), w):
        s = q = 0.0
        for i in range(a, a + w):
            s += z[i]
            q += z[i] * z[i]
            if abs(s) > lim[0] * w or q > lim[1] * w:
                out.append(i)
                break
    return out


def rebuild(b, d, inp, run, L, rl, tol, e, e15, e151, e142, dev, g_ref):
    Z = dict(np.load(run / "records" / f"block_{b}.npz"))
    W, Xa, Xe = inp.weights(b), inp.of("Xl", b, d), inp.of("Xe", b, d)
    Xl, Xt, N = Xa[:e15.n_learn], Xa[e15.n_learn:], len(Xe)
    A = Chip(W, Xl, dev, e15, ss(e151.seed_base, 1, b, d), g_ref)
    A.W = W
    A.place(b, d, e151, e142)
    r = np.random.default_rng(ss(e.seed_base, 4, b, d))
    turn, look, start = r.integers(0, 4 * e.period_check, A.K), int(r.integers(0, e.period_probe)), int(r.integers(0, e.bit_window))
    bursts = [[1000 * i + int(x) for i, x in enumerate(r.integers(0, 1001 - n, 8))] for n in plan_file.BURSTS]
    cnt = {}

    def note(k, a, x):
        c = cnt.setdefault(k, [0, 0])
        c[0] += np.size(a)
        c[1] += int(np.count_nonzero(np.asarray(a) != np.asarray(x)))

    def named(k, S):
        cd, ck, _ = A.out(A.p[None], S, False, None)
        y, p = cd[0].astype(float), A.q / 16 * (4 * ck - A.total(cd))[0]
        f = (y * k["code"]).sum() / (k["code"] ** 2).sum()
        big = np.abs(y - f * k["code"]) / np.abs(k["code"]).mean() > rl["column"]
        s = c151.spread(k["ms"][OFFS.index("p1")], "shrunk")
        return [abs(p[g] - k["p1"][g]) / s[g] > rl["probe"] or big[16 * g:16 * g + 16].any() for g in range(A.K)]

    def policies(z, E, g, k, nm, flagged):
        """Reports and their verifications of group g; z: its statistics over their spread, E its errors."""
        e17 = k["e"][np.r_[16 * g:16 * g + 16, A.C + g]]

        def sure(i):
            i = min(i + 1, N - e.n_verify)
            return any(np.sqrt(np.mean(E[i:i + e.n_verify, c] ** 2)) > tol[1] * e17[c] for c in range(17))
        out = {p: [(i, sure(i)) for i in walk(z[o], L[o])] for p, o in (("online_p1", "p1"), ("online_rows", "rows"))}
        for p, m in (("periodic", e.period_check), ("periodic_quarter", 4 * e.period_check)):
            out[p] = [(i, sure(i)) for i in range(int(turn[g]) % m, N, m) if (np.abs(E[i]) > tol[0] * e17).any()]
        out["probe"] = [(i, sure(i)) for i in range(look, N, e.period_probe)] if nm[g] else []
        out["bits"] = [(i, sure(i)) for i in flagged]
        out["probe+bits"], out["online_p1+probe"] = out["probe"] + out["bits"], out["online_p1"] + out["probe"]
        return out

    def group_view(cd, ck, k, g):
        u = A.after(Xe, ck, A.total(cd), k, None)
        z = {o: u[POS[OFFS.index(o)]][:, g] / c151.spread(k["ms"][OFFS.index(o)], "shrunk")[g] for o in ("p1", "rows")}
        return z, A.errors(Xe, cd, ck, k["kap"])[:, np.r_[16 * g:16 * g + 16, A.C + g]]

    def bit_reports(cd, k, g):
        c = slice(16 * g, 16 * g + 16)
        w = np.minimum(k["ones"], 1 - k["ones"])[:, c] >= tol[2]
        return [start + (i + 1) * e.bit_window - 1 for i, f in enumerate(flat_bits(cd[start:, c], e.bit_window)) if (f & w).any()]
    first = lambda v: min([i + e.n_verify for i, y in v if y], default=-1)  # noqa: E731
    for ti, t in enumerate(e.t):
        k = A.refresh(max(t / 2, 1.0), Xl, Xt, A.gen[0])
        A.seen = []
        S = A.state(t, A.gen[0])
        cd, ck, _ = A.out(Xe, S, False, None)
        nm = named(k, S)
        for g in range(A.K):
            z, E = group_view(cd, ck, k, g)
            o = policies(z, E, g, k, nm, bit_reports(cd, k, g))
            for pi, p in enumerate(POL):
                mine = (len(o[p]), sum(y for _, y in o[p]), first(o[p]))
                note("no fault: reports, confirmations, first confirmation", mine, [Z[x][ti, d, pi, g] for x in ("reports", "false", "healthy_found")])
        g = A.g
        z0, E0 = group_view(cd, ck, k, g)
        for fi, f in enumerate(FAULTS):
            A.f = f
            cf, kf, _ = A.out(Xe, S, False, None)
            z, E = group_view(cf, kf, k, g)
            nf = named(k, S)
            A.f = None
            o = policies(z, E, g, k, nf, bit_reports(cf, k, g))
            note("faults: first confirmation", [first(o[p]) for p in POL], Z["found"][ti, d, fi])
            if f in plan_file.BURST_FAULTS:
                for li, n in enumerate(plan_file.BURSTS):
                    on = np.zeros(N, bool)
                    for s0 in bursts[li]:
                        on[s0:s0 + n] = True
                    o = policies({q: np.where(on, z[q], z0[q]) for q in z}, np.where(on[:, None], E, E0), g, k, nf, [])
                    got = [[any(y and s0 <= i < s0 + n for i, y in o[p]) for p in POL] for s0 in bursts[li]]
                    note("bursts confirmed", got, Z["burst"][ti, d, plan_file.BURST_FAULTS.index(f), li])
    for k_, (n, bad) in cnt.items():
        line(f"B block {b} draw {d}: {k_}", n, bad)


def tables(run, e, N, nb, log):
    Z = [dict(np.load(run / "records" / f"block_{b}.npz")) for b in range(nb)]
    idx = np.random.default_rng(ss(e.seed_base, 11, nb)).integers(0, nb, (e.n_boot, nb))
    cut = lambda v: (v[1:1 + e.n_boot], v[0], v[1 + e.n_boot:])  # noqa: E731

    def mean(x):
        x = np.array([np.asarray(v, float).mean() for v in x])
        return np.concatenate([[x.sum() / nb], x[idx].sum(axis=1) / nb, (x.sum() - x) / (nb - 1)])
    exp, got = [], []

    def put(r, tag, v):
        exp.extend([v[0], *bca(*cut(v))[:2]])
        got.extend([float(r[tag]), float(r[tag + "_lo"]), float(r[tag + "_hi"])])
    look = 17 / e.period_probe
    cost = {"online_p1": 3, "online_rows": 130, "periodic": 2048 / e.period_check, "periodic_quarter": 512 / e.period_check,
            "probe": look, "bits": 0, "probe+bits": look, "online_p1+probe": 3 + look}
    for r in read_csv(run / "healthy.csv"):
        ti, pi = e.t.index(float(r["t_rel"])), POL.index(r["policy"])
        a = mean([z["reports"][ti, :, pi] for z in Z]) / N * 1000
        put(r, "reports_per_1000", a)
        put(r, "false_confirmations_per_1e6", mean([z["false"][ti, :, pi] for z in Z]) / N * 1e6)
        put(r, "healthy_groups_confirmed", mean([z["healthy_found"][ti, :, pi] != -1 for z in Z]))
        ver = a[0] / 1000 * e.n_verify * 2048
        exp += [cost[r["policy"]] + ver, ver, (cost[r["policy"]] + ver) / 2048, 1000 / e.period_probe if "probe" in r["policy"] else 0]
        got += [float(r[c]) for c in ("products_per_inference_and_group", "of_these_verification", "share_of_the_groups_analog_products", "probe_reads_per_1000")]
    same("C healthy.csv", exp, got, 1e-9)
    exp, got = [], []
    keep = {}
    med = [0, 0]
    for r in read_csv(run / "found.csv"):
        ti, pi, fi = e.t.index(float(r["t_rel"])), POL.index(r["policy"]), FAULTS.index(r["fault"])
        T = [z["found"][ti, :, fi, pi] for z in Z]
        for hz in e.horizon:
            v = mean([(x != -1) & (x < hz) for x in T])
            keep[(r["fault"], r["policy"], float(r["t_rel"]), hz)] = v
            put(r, f"found_{hz}", v)
        x = np.sort([1e9 if y == -1 else y for y in np.concatenate(T)])
        m = (x[(len(x) - 1) // 2] + x[len(x) // 2]) / 2
        med[0] += 1
        med[1] += int((r["median_time"] == "") != (m >= 5e8) or (m < 5e8 and abs(float(r["median_time"]) - m) > 1e-9))
    same("C found.csv: shares and intervals", exp, got, 1e-9)
    line("C found.csv: median times", *med)
    exp, got = [], []
    for r in read_csv(run / "bursts.csv"):
        ti, pi, fi, li = e.t.index(float(r["t_rel"])), POL.index(r["policy"]), plan_file.BURST_FAULTS.index(r["fault"]), plan_file.BURSTS.index(int(r["inferences"]))
        v = mean([z["burst"][ti, :, fi, li, :, pi] for z in Z])
        keep[(r["fault"], r["policy"], float(r["t_rel"]), "burst", int(r["inferences"]))] = v
        put(r, "confirmed", v)
    same("C bursts.csv", exp, got, 1e-9)
    tp, hs, M = e.t_primary, e.horizon, plan_file.MAIN
    k = lambda f, p, *x: keep[(f, p, tp) + x]  # noqa: E731
    cl = [k("adc_6_1", "online_p1", hs[0]) - k("adc_6_1", "periodic", hs[0]), k("data_line_open", "online_p1", hs[-1]) - k("data_line_open", "periodic", hs[-1]),
          k("data_line_open", M, hs[-1]) - k("data_line_open", "periodic", hs[-1]), k("adc_6_1", "online_p1", "burst", 100) - k("adc_6_1", "periodic", "burst", 100),
          k("adc_5_1", M, hs[-1]) - k("adc_5_1", "online_p1", hs[-1]), k("adc_6_1", M, hs[1]) - k("adc_6_1", "probe+bits", hs[1])]
    res = [(v[0],) + bca(*cut(v)) for v in cl]
    ps = np.array([r[3] for r in res])
    adj, top = np.zeros(len(ps)), 0.0
    for i, j in enumerate(np.argsort(ps, kind="stable")):
        top = max(top, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = top
    rows = read_csv(run / "primary.csv")
    same("C primary.csv: estimates, intervals, p, Holm", [list(r) + [x] for r, x in zip(res, adj)],
         [[float(r[c]) for c in ("estimate", "lo", "hi", "p", "p_holm")] for r in rows], 1e-8)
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
    kinds = ((plan_file.E122Config, "e12_2"), (plan142.E142Config, "e14_2"), (plan151.E151Config, "e15_1"), (plan15.E15Config, "e15"), (E14Config, "e14"))
    e, e142, e151, e15, e14 = (cls(**{x: as_tuple(v) for x, v in P[k].items()}) for cls, k in kinds)
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    line("A plan: policies, faults, bursts, limits equal the plan file", None, int(not (
        P["policies"] == j(POL) and P["faults"] == j(FAULTS) and P["bursts"] == j(plan_file.BURSTS) and P["burst_faults"] == j(plan_file.BURST_FAULTS)
        and P["main"] == plan_file.MAIN and P["limits"] == [plan_file.LIMITS, plan_file.RENEWAL_LIMITS])))
    if not P["smoke"]:
        line("A plan: parameters equal the plan files", None, int(any(j(dataclasses.asdict(c())) != P[k] for c, k in kinds)))
    inp = {k: v for k, v in cfg["input_sha256"].items() if not (P["smoke"] and k.endswith(".md"))}
    bad = [k for k, v in inp.items() if not same_version(REPO, k, v)]
    line("A hashed inputs of config.json equal the files or a version of them in the history", len(inp), len(bad), note=", ".join(bad))
    part = run / "partial"
    if (part / "prep.npz").exists() and not (part / "prep_fresh.npz").exists():
        (part / "prep_fresh.npz").symlink_to("prep.npz")
    dev = c15.Inputs(0, e15, e14, run)
    fresh = dev if P["smoke"] else c151.Fresh(e151, e15, e14, run, 8)
    nd, nb = len(dev.blocks), len(fresh.blocks)
    need = [f"dev_{b}" for b in range(nd)] + [f"block_{b}" for b in range(nb)]
    line("A records of every job present", len(need), sum(not (run / "records" / f"{n}.npz").exists() for n in need))
    model, g_ref = MODELS[e14.model], E9Config().g_ref
    tol = tolerances(dev, run, e, e15, model, g_ref)
    L = {r["offset"]: (float(r["running_sum"]), float(r["sum_of_squares"])) for r in read_csv(REPO / plan_file.LIMITS)
         if r["read"] == "state" and r["spread"] == "shrunk"}
    rl = {r["comparison"]: float(r["limit"]) for r in read_csv(REPO / plan_file.RENEWAL_LIMITS)}
    for b, d in ([(0, 0), (nb - 1, 1)] if P["smoke"] else [(7, 1), (38, 3), (nb - 4, 0)]):
        rebuild(b, d, fresh, run, L, rl, tol, e, e15, e151, e142, model, g_ref)
    log = (REPO / "logs" / "E12.2" / f"E12.2_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    line("A run log: R2 reports equality", 1, 1 - log.count("every record equal: True"))
    tables(run, e, e15.eval_runs[0] * e15.eval_runs[1], nb, log)
    base.LINES.append(f"R3 independent check: {'PASS' if not base.FAIL else 'FAIL'}")
    print(base.LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E12.2 run {cfg['runstamp']}\n" + "\n".join(base.LINES) + "\n", encoding="utf-8")
    return 0 if not base.FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
