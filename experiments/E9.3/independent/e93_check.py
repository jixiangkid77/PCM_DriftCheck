#!/usr/bin/env python3
"""Independent check of an E9.3 run, written from experiments/E9.3/E9_3_protocol.md and the plan; the
experiment code is not used.

  A  plan, hashed inputs
  B  limits of every rule and rate from all calibration arrays; rho(t); the spread of the probe difference
  C  alarms per window of some evaluation arrays, fault-free and with every fault
  D  every table from the records, with own intervals

    python experiments/E9.3/independent/e93_check.py --run results/E9.3/<runstamp>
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
import E9_3_config as plan_file  # noqa: E402

LINES, FAIL = [], []
DEV = MODELS["hermes1"]


def report(text, n, bad, worst=None, note=""):
    LINES.append(f"{text:<92} {n} values, {bad} differ" + (f", worst {worst:.2e}" if worst is not None else "")
                 + ("  ok" if bad == 0 else "  MISMATCH") + (f"  ({note})" if note else ""))
    print(LINES[-1], flush=True)
    if bad:
        FAIL.append(text)


def same(text, a, b, tol=0.0):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.size != b.size:
        report(text, a.size, a.size, note=f"{a.size} against {b.size}")
        return
    ok = (a == b) | (np.isinf(a) & np.isinf(b))
    with np.errstate(invalid="ignore"):
        rel = np.where(ok, 0.0, np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-12))
    report(text, a.size, int((rel > tol).sum()), float(rel.max()))


def rows(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class Array:
    """Array a of a branch: inputs, and per age the row defects D, probe residuals and scales."""

    def __init__(self, a, branch, ages, e9, seed):
        dv, rd, _, xs = [np.random.default_rng(s) for s in np.random.SeedSequence([e9.seed_base, branch, 16, 1, a]).spawn(4)]
        W = np.clip(dv.normal(0.0, e9.w_sigma, (128, 128)), -1, 1)
        U = np.clip(W.reshape(128, 8, 16).mean(axis=2), -1, 1)
        V = np.hstack([W, U])
        tp, tn = 0.05 + 0.95 * np.maximum(V, 0), 0.05 + 0.95 * np.maximum(-V, 0)
        z = dv.standard_normal((4, 128, 136))
        zr = dv.standard_normal(2)
        self.g = (DEV.program(tp, z[0]), DEV.program(tn, z[1]), DEV.drift_nu(tp, z[2]), DEV.drift_nu(tn, z[3]))
        self.ref = (np.array(float(DEV.program(np.array(e9.g_ref), zr[0]))), np.array(float(DEV.drift_nu(np.array(e9.g_ref), zr[1]))))
        self.X = xs.random((e9.n_mvm, 128))
        other = np.random.default_rng(np.random.SeedSequence([seed, branch, a]))
        target = tp[0, 128]
        stuck = 1.0 if target - 0.05 < 1.0 - target else 0.05
        self.t, first = [], None
        for i, t in enumerate(ages):
            P, N, r = self.read(t, rd)
            first = r if first is None else first
            D = self.defects(P, N)
            now = D.sum(axis=0)
            half, sh = now, 1.0
            if i:
                Ph, Nh, rh = self.read(t / 2, other)
                half, sh = self.defects(Ph, Nh).sum(axis=0), first / rh
            F = np.zeros((128, 4))
            F[:, 0] = N[:, 128] - P[:, 128]
            F[0, 1] = stuck - P[0, 128]
            F[:, 2] = P[:, 0] / 16 if a % 2 == 0 else -N[:, 0] / 16
            F[:, 3] = (P[:, 0] - N[:, 0]) / 16
            self.t.append((D, now, half, first / r, sh, F))

    def read(self, t, rng):
        gp, gn, a, b = self.g
        z = rng.standard_normal((2, 128, 136))
        r = float(DEV.read(self.ref[0], DEV.drifted(self.ref[0], self.ref[1], t), t, rng.standard_normal()))
        return DEV.read(gp, DEV.drifted(gp, a, t), t, z[0]), DEV.read(gn, DEV.drifted(gn, b, t), t, z[1]), r

    @staticmethod
    def defects(P, N):
        L = P - N
        return L[:, 128:] - L[:, :128].reshape(128, 8, 16).sum(axis=2) / 16

    def stat(self, i, ro, sn):
        """Fault-free groups (8 columns) and group 0 with every fault (4 columns)."""
        D, now, half, s, sh, F = self.t[i]
        if ro == 0:
            s = sh = 1.0
        A = np.hstack([D, D[:, :1] + F])
        a = self.X.mean(axis=1)[:, None]
        own = np.r_[np.arange(8), np.zeros(4, int)]
        z = s * (self.X @ A)
        if sn == "u":
            z = z - s * a * now[own]
        elif sn == "uh":
            z = z - sh * a * half[own]
        return z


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
    p = (np.count_nonzero(boot < est) + np.count_nonzero(boot == est) / 2) / len(boot)
    q = lambda v: min(max(v, 0.5 / len(boot)), 1 - 0.5 / len(boot))  # noqa: E731
    z0 = norm.ppf(q(p))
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


def limit(counts, alpha):
    v = np.sort(np.asarray(counts).ravel())
    P = lambda k: (len(v) - np.searchsorted(v, k)) / len(v)  # noqa: E731
    k = 0
    while P(k) > alpha:
        k += 1
    return k, ((alpha - P(k)) / (P(k - 1) - P(k)) if k else 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    a_ = ap.parse_args()
    t0 = time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    tup = lambda v: tuple(map(tup, v)) if isinstance(v, list) else v  # noqa: E731
    e = plan_file.E93Config(**{k: tup(v) for k, v in P["e9_3"].items()})
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    report("A plan: rules, rates, readouts, faults equal the plan file", 4, sum(P[k] != j(getattr(plan_file, k.upper())) for k in ("rules", "rates", "readouts", "faults")))
    if not P["smoke"]:
        report("A plan: parameters equal the plan file", 1, int(j(dataclasses.asdict(plan_file.E93Config())) != P["e9_3"]))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    bad = [k for k, v in cfg["input_sha256"].items() if v is None or not (REPO / k).exists() or sha(REPO / k) != v]
    report("A hashed inputs equal the files now", len(cfg["input_sha256"]), len(bad), note=", ".join(bad))
    e9, e11 = E9Config(), E11Config()
    if P["smoke"]:
        e9, e11 = dataclasses.replace(e9, law_rows=40_000), dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
    ages = P["t_grid"]
    law = build_laws(0, LAW_VARIANTS[0], e9, e11, ages)
    base = np.array([law["base"][("band_direct", "per_time")], law["base"][("band_ratio", "per_time")]], float)
    Z = np.load(run / "records" / "counts.npz")
    RU, RATE, RO = plan_file.RULES, plan_file.RATES, plan_file.READOUTS
    # B
    z = {k: [] for k in ("r", "u", "uh")}
    dif, a2 = np.zeros((2, len(ages), e.n_cal, 8)), 0.0
    for a in range(e.n_cal):
        A = Array(a, 31, ages, e9, e.seed_base)
        for k in z:
            z[k].append(A.stat(0, 0, k)[:, :8])
        a2 += (A.X.mean(axis=1) ** 2).mean() / e.n_cal
        for i, (D, now, half, s, sh, F) in enumerate(A.t):
            dif[0, i, a], dif[1, i, a] = now - half, s * now - sh * half
    s0, x = {}, {}
    for k, v in z.items():
        v = np.hstack(v)
        s0[k] = np.sqrt((v ** 2).mean())
        x[k] = v / s0[k]
    dsd = np.sqrt((dif ** 2).mean(axis=(2, 3)))
    same("B root mean squares at t0, spread of the probe difference", np.r_[[s0[k] for k in ("r", "u", "uh")], dsd.ravel()], np.r_[Z["s0"], Z["dP_sd"].ravel()], 1e-9)
    rho = {"r": base, "u": base, "uh": np.sqrt(base ** 2 + a2 * dsd ** 2 / s0["uh"] ** 2)}
    same("B rho(t) of every statistic and readout", [rho[k] for k in ("r", "u", "uh")], Z["rho"], 1e-9)
    st, cu = [], [0, 0]
    for ui, (name, sn, kind) in enumerate(RU):
        ax = np.abs(x[sn])
        for pi, p in enumerate(RATE):
            L = Z["limits"][ui, pi]
            if kind in ("const", "band"):
                st.append((np.quantile(ax, 1 - p), L[0]))
                continue
            if kind == "comb":
                st.append((np.quantile(ax, 1 - p / 2), L[1]))
            g = np.geomspace(*e.h_grid)
            i = int(np.nonzero(g >= L[0] * (1 - 1e-12))[0][0])
            f = np.linspace(g[i - 1], g[i], e.h_fine)
            q = int(np.argmin(np.abs(f - L[0])))
            cu[0] += 3
            cu[1] += int(abs(f[q] - L[0]) > 1e-9 * L[0]) + int(run_cusum(x[sn], e.cusum_k, L[0], L[1]).mean() > p) \
                + int(run_cusum(x[sn], e.cusum_k, f[q - 1], L[1]).mean() <= p)
    same("B thresholds", [v[0] for v in st], [v[1] for v in st], 1e-9)
    report("B CUSUM limits: on the grid, rate at most p, rate above p one step lower", *cu)
    # C
    pick = [0, 1, e.n_eval // 2, e.n_eval - 1]
    c1, c2 = [0, 0], [0, 0]
    for a in pick:
        A = Array(a, e.branch_eval, ages, e9, e.seed_base)
        for ui, (name, sn, kind) in enumerate(RU):
            for ro in (0, 1):
                for i in range(len(ages)):
                    v = A.stat(i, ro, sn) / (s0[sn] * (1.0 if kind == "const" else rho[sn][ro, i]))
                    for pi in range(len(RATE)):
                        L = Z["limits"][ui, pi]
                        al = np.abs(v) > L[0] if kind in ("const", "band") else run_cusum(v, e.cusum_k, L[0], L[1])
                        w = al.reshape(-1, 100, 12).sum(axis=1)
                        for c_, mine, ref in ((c1, w[:, :8], Z["cnt"][ui, pi, ro, i, a]), (c2, w[:, 8:], Z["cf"][ui, pi, ro, i, a])):
                            c_[0] += mine.size
                            c_[1] += int((mine != ref).sum())
    report(f"C alarms per window, fault-free, arrays {pick}", *c1)
    report(f"C alarms per window with a fault, arrays {pick}", *c2)
    # D
    cnt, cf = Z["cnt"].astype(np.int64), Z["cf"].astype(np.int64)
    n_a = cnt.shape[4]
    idx = np.random.default_rng(np.random.SeedSequence([e.seed_base, 91])).integers(0, n_a, (e.n_boot, n_a))
    U, FA = [r[0] for r in RU], plan_file.FAULTS
    ci = lambda v: (v.mean(), v[idx].mean(axis=1), (v.sum() - v) / (n_a - 1))  # noqa: E731
    w_of = lambda A, n: A if n == 100 else A.reshape(A.shape[:-2] + (-1, n // 100, A.shape[-1])).sum(axis=-2)  # noqa: E731
    share = lambda A, k, g: ((A >= k) + g * (A == k - 1)).reshape(n_a, -1).mean(axis=1)  # noqa: E731
    lims, exp, got = {}, [], []
    for r in rows(run / "rates.csv"):
        n, key = int(r["n"]), (U.index(r["rule"]), RATE.index(float(r["rate"])), RO.index(r["readout"]))
        i = ages.index(float(r["t_rel"]))
        k0 = lims.setdefault((n,) + key + (0,), limit(w_of(cnt[key][0], n), e.alpha_window))
        k = lims.setdefault((n,) + key + (i,), limit(w_of(cnt[key][i], n), e.alpha_window))
        exp += [*k0, *k, share(w_of(cnt[key][i], n), *k0).mean()]
        got += [float(r[c]) for c in ("k_t0", "g_t0", "k", "g", "window_rate_held")]
        if n == 100:
            m, b, jk = ci(cnt[key][i].reshape(n_a, -1).sum(axis=1) / (20 * 8 * 100))
            exp += [m, *bca(b, m, jk)[:2]]
            got += [float(r[c]) for c in ("alarm_rate", "alarm_rate_lo", "alarm_rate_hi")]
    same("D rates.csv", exp, got, 1e-9)
    keep, exp, got = {}, [], []
    for r in rows(run / "power.csv"):
        n, key = int(r["n"]), (U.index(r["rule"]), RATE.index(float(r["rate"])), RO.index(r["readout"]))
        i, f = ages.index(float(r["t_rel"])), FA.index(r["fault"])
        A = w_of(cf[key][i], n)[..., f]
        v = ci(share(A, *lims[(n,) + key + (i,)]))
        keep[(n,) + key + (i, f)] = v
        exp += [v[0], *bca(v[1], v[0], v[2])[:2], share(A, *lims[(n,) + key + (0,)]).mean()]
        got += [float(r[c]) for c in ("power", "power_lo", "power_hi", "power_held")]
    same("D power.csv", exp, got, 1e-9)
    best = {(n, u, ro): int(np.argmax([np.mean([keep[(n, u, p, ro, 0, f)][0] for f in range(4)]) for p in range(len(RATE))]))
            for n in e.windows for u in range(len(U)) for ro in (0, 1)}
    exp, got = [], []
    for r in rows(run / "best.csv"):
        n, u, ro = int(r["n"]), U.index(r["rule"]), RO.index(r["readout"])
        v = keep[(n, u, best[(n, u, ro)], ro, ages.index(float(r["t_rel"])), FA.index(r["fault"]))]
        exp += [RATE[best[(n, u, ro)]], v[0], *bca(v[1], v[0], v[2])[:2]]
        got += [float(r[c]) for c in ("rate", "power", "power_lo", "power_hi")]
    same("D best.csv", exp, got, 1e-9)
    end = len(ages) - 1
    at = lambda u, p, f: keep[(100, U.index(u), p, 0, end, FA.index(f))]  # noqa: E731
    b_ = lambda u, f: at(u, best[(100, U.index(u), 0)], f)  # noqa: E731
    cl = [(at("band_r", 1, FA[0]), at("const_r", 1, FA[0])), (at("band_r", 3, FA[0]), at("const_r", 3, FA[0])), (b_("band_r", FA[0]), b_("const_r", FA[0])),
          (b_("band_u", FA[3]), b_("const_u", FA[3])), (b_("comb_u", FA[3]), b_("band_u", FA[3])), (b_("comb_u", FA[3]), b_("band_r", FA[3]))]
    res = []
    for p, q in cl:
        d = [u - v for u, v in zip(p, q)]
        res.append([d[0], *bca(d[1], d[0], d[2])])
    ps = np.array([r[3] for r in res])
    adj, top = np.zeros(6), 0.0
    for i, k in enumerate(np.argsort(ps, kind="stable")):
        top = max(top, min(1.0, (6 - i) * ps[k]))
        adj[k] = top
    pr = rows(run / "primary.csv")
    same("D primary.csv", [r + [h] for r, h in zip(res, adj)], [[float(r[c]) for c in ("estimate", "lo", "hi", "p", "p_holm")] for r in pr], 1e-9)
    same("D limits.csv", [[float(r["limit"]), float(r["shewhart_limit"])] for r in rows(run / "limits.csv")], Z["limits"], 1e-12)
    log = (REPO / "logs" / "E9.3" / f"E9.3_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    report("D run log: primary claims equal primary.csv, R2 reports equality", len(pr) + 1, int("counts equal: True" not in log) + sum(
        f"{r['id']} {r['claim']}: {float(r['estimate']):+.4f} ({float(r['lo']):+.4f} to {float(r['hi']):+.4f}), p {float(r['p']):.4f}, Holm {float(r['p_holm']):.4f}" not in log for r in pr))
    LINES.append(f"R3 independent check: {'PASS' if not FAIL else 'FAIL'}")
    print(LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E9.3 run {cfg['runstamp']}\n" + "\n".join(LINES) + "\n", encoding="utf-8")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
