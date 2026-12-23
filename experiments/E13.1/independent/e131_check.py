#!/usr/bin/env python3
"""Independent check of an E13.1 run, written from experiments/E13.1/E13_1_protocol.md, E13's protocol
(shared draws) and the plan; the experiment code of E13.1 and E13 is not used.

  A  plan, hashed inputs
  B  arrays of five configurations rebuilt: limits, measured scales, alarms per window
  C  every table from the records, with own intervals

    python experiments/E13.1/independent/e131_check.py --run results/E13.1/<runstamp>
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as LAW_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E13_1_config as plan_file  # noqa: E402

DEV = MODELS["hermes1"]
LINES, FAIL = [], []


def report(text, n, bad, worst=None, note=""):
    LINES.append(f"{text:<92} {n} values, {bad} differ" + (f", worst {worst:.2e}" if worst is not None else "")
                 + ("  ok" if bad == 0 else "  MISMATCH") + (f"  ({note})" if note else ""))
    print(LINES[-1], flush=True)
    if bad:
        FAIL.append(text)


def same(text, a, b, tol):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.size != b.size:
        report(text, a.size, a.size, note=f"{a.size} against {b.size}")
        return
    rel = np.where(a == b, 0.0, np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-12))
    report(text, a.size, int((rel > tol).sum()), float(rel.max()))


def rows(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def tag(c):
    return "baseline" if c[2] == 0 else f"{c[0]}__{c[1]}__f{c[2]:g}"


def build(conf, a, e9):
    """E13's array a of the measured model: weights, devices, the shared normal mixed into one deviation."""
    st, qu, f = conf
    dv, rd, _, xs = [np.random.default_rng(s) for s in np.random.SeedSequence([e9.seed_base, e9.branch_eval, 16, 1, a]).spawn(4)]
    W = np.clip(dv.normal(0.0, e9.w_sigma, (128, 128)), -1, 1)
    V = np.hstack([W, np.clip(W.reshape(128, 8, 16).mean(axis=2), -1, 1)])
    tp, tn = 0.05 + 0.95 * np.maximum(V, 0), 0.05 + 0.95 * np.maximum(-V, 0)
    z, zr = dv.standard_normal((4, 128, 136)), dv.standard_normal(2)
    if f > 0:
        g = np.random.default_rng(np.random.SeedSequence([20261234, 132, a, ("row", "column", "array").index(st), ("nu", "prog").index(qu)]))
        if st == "row":
            S = np.repeat(g.standard_normal(128)[:, None], 272, axis=1)
        elif st == "column":
            S = np.repeat(g.standard_normal(272)[None], 128, axis=0)
        else:
            S = np.full((128, 272), float(g.standard_normal()))
        k = 0 if qu == "prog" else 2
        z[k], z[k + 1] = (np.sqrt(1 - f) * z[k + i] + np.sqrt(f) * S[:, 136 * i:136 * (i + 1)] for i in (0, 1))
        if st == "array":
            zr[k // 2] = np.sqrt(1 - f) * zr[k // 2] + np.sqrt(f) * S[0, 0]
    ref = (np.array(float(DEV.program(np.array(e9.g_ref), zr[0]))), np.array(float(DEV.drift_nu(np.array(e9.g_ref), zr[1]))))
    return (DEV.program(tp, z[0]), DEV.program(tn, z[1]), DEV.drift_nu(tp, z[2]), DEV.drift_nu(tn, z[3])), ref, xs.random((e9.n_mvm, 128)), rd


def run_cusum(x, k, h, c):
    up, dn = np.zeros(x.shape[1]), np.zeros(x.shape[1])
    out = np.zeros(x.shape, bool)
    for i in range(len(x)):
        up = np.where(up + x[i] - k > 0, up + x[i] - k, 0.0)
        dn = np.where(dn - x[i] - k > 0, dn - x[i] - k, 0.0)
        out[i] = (up > h) | (dn > h) | (np.abs(x[i]) > c)
        up, dn = np.where(out[i], 0.0, up), np.where(out[i], 0.0, dn)
    return out


def bca(boot, est, jack, level=0.95):
    q = lambda v: min(max(v, 0.5 / len(boot)), 1 - 0.5 / len(boot))  # noqa: E731
    z0 = norm.ppf(q((np.count_nonzero(boot < est) + np.count_nonzero(boot == est) / 2) / len(boot)))
    n = len(jack)
    u = (n - 1) * (jack.mean() - jack)
    v2 = (u ** 2).sum() / n ** 2
    a = (u ** 3).sum() / n ** 3 / (6 * v2 ** 1.5) if v2 > 0 else 0.0
    ends = [np.percentile(boot, 100 * norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))) for z in norm.ppf([(1 - level) / 2, (1 + level) / 2])]
    w = norm.ppf(q((np.count_nonzero(boot < 0) + np.count_nonzero(boot == 0) / 2) / len(boot))) - z0
    pv = 1 / len(boot)
    if 1 + a * w > 0:
        lv = norm.cdf(w / (1 + a * w) - z0)
        pv = min(max(2 * min(lv, 1 - lv), 1 / len(boot)), 1.0)
    return ends[0], ends[1], pv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    t0 = time.time()
    run = Path(args.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    tup = lambda v: tuple(map(tup, v)) if isinstance(v, list) else v  # noqa: E731
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    e = plan_file.E131Config(**{k: tup(v) for k, v in P["e13_1"].items()})
    report("A plan: rules, faults, readouts equal the plan file", 3, sum(P[k] != j(getattr(plan_file, k.upper())) for k in ("rules", "faults", "readouts")))
    want = [["none", "none", 0.0]] + [[s, q, f] for s in plan_file.STRUCTURES for q in plan_file.QUANTITIES for f in e.f_grid]
    report("A plan: configurations", len(want), int(P["configurations"] != want))
    if not P["smoke"]:
        report("A plan: parameters equal the plan file", 1, int(j(dataclasses.asdict(plan_file.E131Config())) != P["e13_1"]))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    bad = [k for k, v in cfg["input_sha256"].items() if v is None or not (REPO / k).exists() or sha(REPO / k) != v]
    report("A hashed inputs equal the files now", len(cfg["input_sha256"]), len(bad), note=", ".join(bad))
    e9, ages = E9Config(), P["t_grid"]
    law = build_laws(0, LAW_VARIANTS[0], e9, E11Config(), ages)
    base = [np.asarray(law["base"][("band_direct", "per_time")]), np.asarray(law["base"][("band_ratio", "per_time")])]
    confs = [tuple(c) for c in want]
    recs = {c: {k: v for k, v in np.load(run / "records" / f"{tag(c)}.npz").items()} for c in confs}
    # B
    f_ = 0.3 if 0.3 in e.f_grid else e.f_grid[0]
    for c in [confs[0], ("row", "prog", f_), ("column", "nu", f_), ("column", "prog", f_), ("array", "prog", f_)]:
        Z = recs[c]
        lim, sc, cnt = [[], []], [[], []], [0, 0]
        for a in (0, e.n_eval - 1):
            (gp, gn, np_, nn_), ref, X, rd = build(c, a, e9)
            s1, s2 = [np.random.default_rng(s) for s in np.random.SeedSequence([e.seed_base, a]).spawn(2)]
            Xc, Xt = s1.random((e.n_cal_inf, 128)), s2.random((e.n_test, 128))
            r0 = m0 = None
            L, S0 = {}, {}
            for i, t in enumerate(ages):
                z = rd.standard_normal((2, 128, 136))
                A, B = DEV.read(gp, DEV.drifted(gp, np_, t), t, z[0]), DEV.read(gn, DEV.drifted(gn, nn_, t), t, z[1])
                rr = float(DEV.read(ref[0], DEV.drifted(ref[0], ref[1], t), t, rd.standard_normal()))
                r0 = rr if r0 is None else r0
                D = (A - B)[:, 128:] - (A - B)[:, :128].reshape(128, 8, 16).sum(axis=2) / 16
                F = np.column_stack([D[:, 0] + (A[:, 0] if a % 2 == 0 else -B[:, 0]) / 16, D[:, 0] - (A - B)[:, 128]])
                all_ = np.hstack([D, F])
                Pr = D.sum(axis=0)[np.r_[np.arange(8), 0, 0]]

                def z_of(Y, sn):
                    v = Y @ all_
                    return v if sn == "r" else v - np.outer(Y.mean(axis=1), Pr)
                m = np.sqrt((z_of(Xt, "u")[:, :8] ** 2).mean())
                m0 = m if m0 is None else m0
                if i == 0:
                    for ui, (name, sn, kind, _) in enumerate(plan_file.RULES):
                        x = z_of(Xc, sn)[:, :8]
                        S0[ui] = np.sqrt((x ** 2).mean())
                        x = x / S0[ui]
                        L[ui] = Z["lim"][ui, :, a]
                        if kind == "band":
                            lim[0].append(np.quantile(np.abs(x), 1 - e.fpr0))
                            lim[1].append(L[ui][0])
                            al = np.abs(x) > L[ui][0]
                        else:
                            lim[0].append(np.quantile(np.abs(x), 1 - e.fpr0 / 2))
                            lim[1].append(L[ui][1])
                            al = run_cusum(x, e.cusum_k, L[ui][0], L[ui][1])
                            g = np.geomspace(*e.h_grid)
                            q = int(np.nonzero(g >= L[ui][0] * (1 - 1e-12))[0][0])
                            fine = np.linspace(g[q - 1], g[q], e.h_fine)
                            w = int(np.argmin(np.abs(fine - L[ui][0])))
                            low = fine[w - 1] if w else g[q - 1]
                            cnt[0] += 2
                            cnt[1] += int(al.mean() > e.fpr0) + int(run_cusum(x, e.cusum_k, low, L[ui][1]).mean() <= e.fpr0)
                        w = al.reshape(-1, 100, 8).sum(axis=1)
                        cnt[0] += w.size
                        cnt[1] += int((w != Z["cal_w"][ui, a]).sum())
                for ro in (0, 1):
                    s = r0 / rr if ro else 1.0
                    sc[0].append(s * m / m0)
                    sc[1].append(Z["scale"][ro, i, a])
                    for ui, (name, sn, kind, how) in enumerate(plan_file.RULES):
                        x = s * z_of(X, sn) / S0[ui] / (base[ro][i] if how == "law" else s * m / m0)
                        al = np.abs(x) > L[ui][0] if kind == "band" else run_cusum(x, e.cusum_k, L[ui][0], L[ui][1])
                        w = al.reshape(-1, 100, 10).sum(axis=1)
                        cnt[0] += w.size
                        cnt[1] += int((w[:, :8] != Z["ev_w"][ui, ro, i, a]).sum() + (w[:, 8:].T != Z["ft_w"][:, ui, ro, i, a]).sum())
        same(f"B {tag(c)}: thresholds", lim[0], lim[1], 1e-8)
        same(f"B {tag(c)}: measured scales", sc[0], sc[1], 1e-9)
        report(f"B {tag(c)}: CUSUM limits and alarms per window, arrays 0 and {e.n_eval - 1}", *cnt)
    # C
    n = e.n_eval
    idx = np.random.default_rng(np.random.SeedSequence([e.seed_base, 91])).integers(0, n, (e.n_boot, n))
    ci = lambda c, d: (c.sum() / (n * d), c[idx].sum(axis=1) / (n * d), (c.sum() - c) / ((n - 1) * d))  # noqa: E731  counts c of d per array
    RU, keep, exp, got = [r[0] for r in plan_file.RULES], {}, [], []
    for r in rows(run / "fpr.csv"):
        c = (r["structure"], r["quantity"], float(r["f"]))
        ui, ro, i = RU.index(r["rule"]), plan_file.READOUTS.index(r["readout"]), ages.index(float(r["t_rel"]))
        per = recs[c]["ev_w"][ui, ro, i].reshape(n, -1).sum(axis=1).astype(float)
        v = keep[("f", c, ui, ro, i)] = ci(per, e9.n_mvm * 8.0)
        per = per / (e9.n_mvm * 8)
        exp += [v[0], *bca(v[1], v[0], v[2])[:2], np.quantile(per, 0.9), per.max(), (per > e.fpr_budget_ucb).mean(), np.median(recs[c]["scale"][ro, i])]
        got += [float(r[k]) for k in ("fpr", "fpr_lo", "fpr_hi", "array_p90", "array_max", "arrays_above_budget", "scale_measured_median")]
    same("C fpr.csv", exp, got, 1e-9)
    exp, got = [], []
    for r in rows(run / "power.csv"):
        c = (r["structure"], r["quantity"], float(r["f"]))
        ui, ro, i, f = RU.index(r["rule"]), plan_file.READOUTS.index(r["readout"]), ages.index(float(r["t_rel"])), plan_file.FAULTS.index(r["fault"])
        w = recs[c]["ev_w"][ui, ro, i].ravel()
        k = 0
        while (w >= k).mean() > e.alpha_window:
            k += 1
        v = keep[("p", c, ui, ro, i, f)] = ci((recs[c]["ft_w"][f, ui, ro, i] >= k).sum(axis=1).astype(float), recs[c]["ft_w"].shape[-1])
        exp += [k, v[0], *bca(v[1], v[0], v[2])[:2]]
        got += [float(r[x]) for x in ("k", "power", "power_lo", "power_hi")]
    same("C power.csv", exp, got, 1e-9)
    i = ages.index(1e4)
    fa = lambda c, u: keep[("f", c, RU.index(u), 0, i)]  # noqa: E731
    pw = lambda c, u: keep[("p", c, RU.index(u), 0, i, 0)]  # noqa: E731
    cn, cp, rp, b0 = ("column", "nu", f_), ("column", "prog", f_), ("row", "prog", f_), confs[0]
    res = []
    for x, y in ((fa(cn, "comb_u"), fa(cn, "band_r")), (fa(rp, "comb_um"), fa(rp, "comb_u")), (pw(cp, "comb_um"), pw(cp, "band_r")), (pw(cp, "comb_um"), pw(b0, "comb_um"))):
        d = [u - v for u, v in zip(x, y)]
        res.append([d[0], *bca(d[1], d[0], d[2])])
    ps = np.array([r[3] for r in res])
    adj, top = np.zeros(4), 0.0
    for q, k in enumerate(np.argsort(ps, kind="stable")):
        top = max(top, min(1.0, (4 - q) * ps[k]))
        adj[k] = top
    pr = rows(run / "primary.csv")
    same("C primary.csv", [r + [h] for r, h in zip(res, adj)], [[float(r[c]) for c in ("estimate", "lo", "hi", "p", "p_holm")] for r in pr], 1e-9)
    log = (REPO / "logs" / "E13.1" / f"E13.1_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    report("C run log: R0 and R2 report equality, primary claims equal primary.csv", 2 + len(pr), int("E13's records: True" not in log) + int("counts equal: True" not in log) + sum(
        f"{r['id']} {r['claim']}: {float(r['estimate']):+.4f} ({float(r['lo']):+.4f} to {float(r['hi']):+.4f}), p {float(r['p']):.4f}, Holm {float(r['p_holm']):.4f}" not in log for r in pr))
    LINES.append(f"R3 independent check: {'PASS' if not FAIL else 'FAIL'}")
    print(LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E13.1 run {cfg['runstamp']}\n" + "\n".join(LINES) + "\n", encoding="utf-8")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
