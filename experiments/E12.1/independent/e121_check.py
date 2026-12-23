#!/usr/bin/env python3
"""Independent check of an E12.1 run, written from experiments/E12.1/E12_1_protocol.md and the plan;
the experiment code of E12.1 is not used. The arrays are rebuilt with the independent check of
E14.1 (e141_check.py), which was compared with E14.1's records.

  A  plan, hashed inputs
  B  tolerances, alarms, triggers, failed verifications and first times of some arrays
  C  every table from the records, with own intervals

    python experiments/E12.1/independent/e121_check.py --run results/E12.1/<runstamp>
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "E14.1" / "independent"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]
import e141_check as base  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E14_config import E14Config  # noqa: E402
import E12_1_config as plan_file  # noqa: E402
import E14_1_config as p141  # noqa: E402

line, same, read_csv, ss = base.line, base.same, base.read_csv, base.ss


def triggers(al, k, n):
    """Per column: positions at which k alarms lie within the last n inferences, restarted each time."""
    out = np.zeros(al.shape, bool)
    for j in range(al.shape[1]):
        recent = []
        for i in np.nonzero(al[:, j])[0].tolist():
            recent = [r for r in recent if r > i - n] + [i]
            if len(recent) >= k:
                out[i, j] = True
                recent = []
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--blocks", type=int, nargs="*", default=None)
    a_ = ap.parse_args()
    t0 = time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    tup = lambda v: tuple(map(tup, v)) if isinstance(v, list) else v  # noqa: E731
    j_ = lambda x: json.loads(json.dumps(x))  # noqa: E731
    e = plan_file.E121Config(**{k: tup(v) for k, v in P["e12_1"].items()})
    line("A plan: sources, triggers, checks, faults equal the plan file", 4, sum(P[k] != j_(getattr(plan_file, k.upper())) for k in ("sources", "triggers", "checks", "faults")))
    if not P["smoke"]:
        line("A plan: parameters equal the plan file", 1, int(j_(dataclasses.asdict(plan_file.E121Config())) != P["e12_1"]))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    bad = [k for k, v in cfg["input_sha256"].items() if v is None or not (REPO / k).exists() or sha(REPO / k) != v]
    line("A hashed inputs equal the files now", len(cfg["input_sha256"]), len(bad), note=", ".join(bad))
    src = REPO / "results" / "E14.1" / P["e14_1_run"]
    q141 = json.loads((src / "config.json").read_text(encoding="utf-8"))["plan"]
    e1 = p141.E141Config(**{k: tup(v) for k, v in q141["e14_1"].items()})
    e14 = E14Config(**{k: tup(v) for k, v in q141["e14"].items()})
    grid = q141["t_grid"]
    names = [r[0] for r in p141.RULES]
    SO, FT = plan_file.SOURCES, plan_file.FAULTS
    todo = P["blocks"]
    nb_all = len(list((src / "records").glob("block_*.npz")))
    # k of the window trigger
    pool = {s: [] for s in SO}
    for b in range(nb_all):
        with np.load(src / "records" / f"block_{b}.npz") as Z:
            c = Z["cal_w"][:, 0, 0]
        for s in SO:
            pool[s].append(c[names.index(s)].ravel())
    k_w = [base.first_k(np.concatenate(pool[s]), e.alpha_window) for s in SO]
    # B
    net = base.Net()
    blocks = base.choose(net, e14)
    J = np.load(src / "partial" / "prep.npz") if (src / "partial" / "prep.npz").exists() else np.load(run / "partial" / "prep.npz")
    dev, g_ref = base.MODELS[e14.model], E9Config().g_ref
    ages = sorted(set(grid) | {t / 2 for t in grid[1:]})
    pick = a_.blocks if a_.blocks is not None else [todo[0], todo[len(todo) // 2], todo[-1]]
    for b in sorted(set(pick)):
        n, r0, c0, cb = blocks[b]
        M = net.matrix(n)
        W = (M / np.abs(M).max())[r0:r0 + 128, c0:c0 + cb]
        K = cb // 16
        T = 0.95 * np.hstack([W, np.clip(W.reshape(128, K, 16).mean(axis=2), -1, 1)])
        want = 2 * 0.05 * T.size + np.abs(T).sum()
        R = dict(np.load(src / "records" / f"block_{b}.npz"))
        Z = dict(np.load(run / "records" / f"block_{b}.npz"))
        q = float(R["q"][0])

        def codes(X, S):
            y = X @ (S[2] - S[3])
            return base.to_code(y[:, :cb], q, 8), base.to_code(y[:, cb:], q / 4, 10)
        err = [[[], []] for _ in e.t]
        for d in range(e1.draws_design):
            st = base.device_states(W, dev, ss(e1.seed_base, 2, b, d), ages, e14, g_ref)[0]
            X = J[f"Xc{b}"][d % e1.draws] / 255.0
            for i, t in enumerate(e.t):
                S = st[ages.index(t)]
                cd, ck = codes(X, S)
                al = want / (S[2] + S[3]).sum()
                E = np.abs(al * np.hstack([cd * q, ck * q / 4]) - X @ T)
                err[i][0].append(E[:, :cb].astype(np.float64).ravel())
                err[i][1].append(E[:, cb:].ravel())
        lev = 1 - e.alpha_v / 17
        tol = np.array([[np.quantile(np.concatenate(v), lev, method="higher") for v in x] for x in err])
        same(f"B block {b}: column tolerances", tol, Z["tol"], 1e-9)
        del err
        cnt = {k: [0, 0] for k in ("trig", "any", "false_columns", "false_probe", "found", "first", "n_trig", "probe_fails", "column_fails")}

        def note(k, mine, ref, tol_=0.0):
            mine, ref = np.asarray(mine, float), np.asarray(ref, float)
            cnt[k][0] += mine.size
            cnt[k][1] += int((np.abs(mine - ref) > tol_).sum())
        for d in ([0] if P["smoke"] else [0, e1.draws - 1]):
            st, tp = base.device_states(W, dev, ss(e1.seed_base, 1, b, d), ages, e14, g_ref)
            rf = np.random.default_rng(ss(e1.seed_base, 3, b, d))
            g, i1, j1 = int(rf.integers(K)), int(rf.integers(128)), int(rf.integers(16))
            cells = rf.choice(128 * 16, size=8, replace=False)
            pol = (b + d) % 2
            X = J[f"Xe{b}"][d] / 255.0
            N = len(X)
            gold = X @ T
            for i, t in enumerate(e.t):
                S = st[ages.index(t)]
                ti = grid.index(t)
                cd, ck = codes(X, S)
                al = want / (S[2] + S[3]).sum()
                offc = np.abs(al * q * cd - gold[:, :cb]) > tol[i, 0]
                offk = np.abs(al * q / 4 * ck - gold[:, cb:]) > tol[i, 1]
                failh = offc.reshape(N, K, 16).any(axis=2) | offk
                res = (4 * ck - cd.reshape(N, K, 16).sum(axis=2)) * q / 16
                rfs, ffs = [], []
                for f in FT:
                    D, k = cd[:, 16 * g:16 * g + 16].copy(), ck[:, g].copy()
                    if f.startswith("adc"):
                        D[:, j1] = base.force_bit(D[:, j1], int(f[4]), int(f[6]))
                    else:
                        P_, N_ = S[2].copy(), S[3].copy()
                        col = cb + g if f.startswith("checksum") else 16 * g + j1
                        if "pair" in f:
                            P_[:, col] = N_[:, col] = 0.0
                        elif "line" in f:
                            (P_ if pol == 0 else N_)[:, col] = 0.0
                        else:
                            P_[i1, col] = 1.0 if tp[i1, col] - 0.05 < 1 - tp[i1, col] else 0.05
                        y = X @ (P_[:, col] - N_[:, col])
                        if f.startswith("checksum"):
                            k = base.to_code(y, q / 4, 10)
                        else:
                            D[:, j1] = base.to_code(y, q, 8)
                    rfs.append((4 * k - D.sum(axis=1)) * q / 16)
                    ffs.append((np.abs(al * q * D - gold[:, 16 * g:16 * g + 16]) > tol[i, 0]).any(axis=1) | (np.abs(al * q / 4 * k - gold[:, cb + g]) > tol[i, 1]))
                full, fails = np.column_stack([res] + rfs), np.column_stack([failh] + ffs)
                own = np.r_[np.arange(K), np.full(len(FT), g)]
                note("column_fails", np.array(ffs).mean(axis=1), Z["column_fails"][:, i, d], 1e-12)
                lim = norm.ppf(1 - e.alpha_v / 4) * R["dP_sd"][0, :, 0, 0, ti]
                Pn, Ph = R["P"][0, :, 0, 0, ti, d], R["P"][1, :, 0, 0, ti, d]
                bad_f = np.array([[abs(R["Pf"][p141.FAULTS.index(f), v, 0, 0, ti, d] - Ph[v, g]) > lim[v] for v in (0, 1)] for f in FT]).any(axis=1)
                bad_h = (np.abs(Pn - Ph) > lim[:, None]).any(axis=0)
                note("probe_fails", bad_f, Z["probe_fails"][:, i, d])
                note("false_probe", bad_h, Z["false_probe"][i, d])
                amp = X.sum(axis=1) / R["p_m"].sum()
                law = np.asarray(J["law_base_direct"])
                for si, s in enumerate(SO):
                    ui = names.index(s)
                    _, sn, kind = p141.RULES[ui]
                    x = full
                    if sn != "r":
                        x = full - np.outer(amp, (Ph if sn == "pm_half" else Pn)[1, own])
                    x = x / R["s0"][p141.STATS.index(sn), 0, 0, d] / (law[ti] if kind == "band" else R["rho"][p141.STATS.index(sn), 0, 0, ti])
                    L = R["theta0"][ui, :, 0, 0, d]
                    A = np.abs(x) > L[0] if kind != "comb" else base.scalar_cusum(x, e1.cusum_k, L[0], L[1])
                    for tr, T_ in enumerate((A, triggers(A, k_w[si], e.window))):
                        note("trig", T_[:, :K].sum(axis=0), Z["trig"][si, tr, i, d])
                        note("any", T_[:, :K].any(axis=1).sum(), Z["any"][si, tr, i, d])
                        note("false_columns", (T_[:, :K] & failh).sum(axis=0), Z["false_columns"][si, tr, i, d])
                        for fi in range(len(FT)):
                            w = np.nonzero(T_[:, K + fi])[0]
                            v = np.nonzero(T_[:, K + fi] & fails[:, K + fi])[0]
                            first = w[0] if w.size else N
                            note("first", first, Z["first"][si, tr, fi, i, d])
                            note("n_trig", w.size, Z["n_trig"][si, tr, fi, i, d])
                            note("found", [v[0] if v.size else N, first if bad_f[fi] else N], Z["found"][si, tr, :, fi, i, d])
        for k, v in cnt.items():
            line(f"B block {b}: {k}", *v)
    # C
    Zs = [dict(np.load(run / "records" / f"block_{b}.npz")) for b in todo]
    N = J[f"Xe{todo[0]}"].shape[1]
    D, nb = e1.draws, len(todo)
    idx = np.random.default_rng(ss(e.seed_base, 11)).integers(0, nb, (e.n_boot, nb))
    keep, exp, got = {}, [], []
    for r in read_csv(run / "faults.csv"):
        kx = (SO.index(r["source"]), plan_file.TRIGGERS.index(r["trigger"]), plan_file.CHECKS.index(r["check"]), FT.index(r["fault"]), e.t.index(float(r["t_rel"])))
        v = np.array([z["found"][kx] if kx[2] < 2 else np.minimum(z["found"][kx[0], kx[1], 0, kx[3], kx[4]], z["found"][kx[0], kx[1], 1, kx[3], kx[4]]) for z in Zs])
        a = base.ratio([(x < N).sum() for x in v], [D] * nb, idx)
        keep[kx] = a
        w = np.sort(np.where(v < N, v + 1.0, np.inf).ravel())
        exp += [a[0], *base.bca(a[1], a[0], a[2])[:2], w[(w.size - 1) // 2], (v < 1000).mean(),
                np.mean([z["n_trig"][kx[0], kx[1], kx[3], kx[4]] for z in Zs]),
                np.mean([z["column_fails"][kx[3], kx[4]] for z in Zs]), np.mean([z["probe_fails"][kx[3], kx[4]] for z in Zs])]
        got += [float(r[c]) for c in ("found", "found_lo", "found_hi", "median_time", "found_1000", "triggers", "columns_fail", "probe_fails")]
    fin = [i for i, (x, y) in enumerate(zip(exp, got)) if not (math.isinf(x) and math.isinf(y))]
    same("C faults.csv", [exp[i] for i in fin], [got[i] for i in fin], 1e-9)
    exp, got = [], []
    for r in read_csv(run / "cost.csv"):
        si, tr, ch, i = SO.index(r["source"]), plan_file.TRIGGERS.index(r["trigger"]), plan_file.CHECKS.index(r["check"]), e.t.index(float(r["t_rel"]))
        den = [N * D] * nb
        tg = base.ratio([z["trig"][si, tr, i].sum() for z in Zs], den, idx)
        keep[("trig", si, tr, i)] = tuple(1000 * x for x in tg)
        fa, wk = [], []
        for b, z in zip(todo, Zs):
            tg_, fc, fp = z["trig"][si, tr, i], z["false_columns"][si, tr, i], z["false_probe"][i]
            fa.append({0: fc, 1: np.where(fp, tg_, 0), 2: np.where(fp, tg_, fc)}[ch].sum())
            wk.append((tg_.sum() * 17 / blocks[b][3] if ch != 1 else 0) + (2 * z["any"][si, tr, i].sum() if ch != 0 else 0))
        for a, f in ((tg, 1e3), (base.ratio(fa, den, idx), 1e6), (base.ratio(wk, den, idx), 1)):
            exp += [f * a[0]] + [f * x for x in base.bca(a[1], a[0], a[2])[:2]]
        got += [float(r[c]) for c in ("triggers_per_1000", "triggers_lo", "triggers_hi", "false_confirmations_per_1e6", "false_lo", "false_hi",
                                      "added_work", "added_work_lo", "added_work_hi")]
    same("C cost.csv", exp, got, 1e-9)
    exp, got = [], []
    for r in read_csv(run / "schedule.csv"):
        a = base.ratio([z["probe_fails"][FT.index(r["fault"]), e.t.index(float(r["t_rel"]))].sum() for z in Zs], [D] * nb, idx)
        exp += [a[0], *base.bca(a[1], a[0], a[2])[:2], 2 / float(r["period"]), float(r["period"]) / 2]
        got += [float(r[c]) for c in ("found", "found_lo", "found_hi", "added_work", "median_time")]
    same("C schedule.csv", exp, got, 1e-9)
    i, C_, B_ = e.t.index(e.t_primary), SO.index("comb_pm"), SO.index("band")
    f_ = FT.index
    cl = [(keep[(C_, 1, 1, f_("data_line_open"), i)], keep[(B_, 0, 0, f_("data_line_open"), i)]),
          (keep[(C_, 1, 0, f_("adc_6_1"), i)], keep[(B_, 0, 0, f_("adc_6_1"), i)]), (keep[(C_, 1, 0, f_("adc_5_1"), i)], keep[(B_, 1, 0, f_("adc_5_1"), i)]),
          (keep[(C_, 1, 1, f_("data_line_open"), i)], keep[(C_, 1, 0, f_("data_line_open"), i)]), (keep[("trig", C_, 1, i)], keep[("trig", B_, 0, i)])]
    res = []
    for p, q_ in cl:
        dd = [x - y for x, y in zip(p, q_)]
        res.append([dd[0], *base.bca(dd[1], dd[0], dd[2])])
    ps = np.array([r[3] for r in res])
    adj, top = np.zeros(len(ps)), 0.0
    for r_, k in enumerate(np.argsort(ps, kind="stable")):
        top = max(top, min(1.0, (len(ps) - r_) * ps[k]))
        adj[k] = top
    pr = read_csv(run / "primary.csv")
    same("C primary.csv", [r + [h] for r, h in zip(res, adj)], [[float(r[c]) for c in ("estimate", "lo", "hi", "p", "p_holm")] for r in pr], 1e-9)
    log = (REPO / "logs" / "E12.1" / f"E12.1_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    line("C run log: R0a, R0b and R2 report equality, primary claims equal primary.csv", 3 + len(pr),
         sum(s not in log for s in ("equal E14.1's records: True", "equal E11's records: True", "computed again, equal: True")) + sum(
             f"{r['id']} {r['claim']}: {float(r['estimate']):+.4f} ({float(r['lo']):+.4f} to {float(r['hi']):+.4f}), p {float(r['p']):.4f}, Holm {float(r['p_holm']):.4f}" not in log for r in pr))
    base.LINES.append(f"R3 independent check: {'PASS' if not base.FAIL else 'FAIL'}")
    print(base.LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E12.1 run {cfg['runstamp']}\n" + "\n".join(base.LINES) + "\n", encoding="utf-8")
    return 0 if not base.FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
