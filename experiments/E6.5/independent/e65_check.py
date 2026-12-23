#!/usr/bin/env python3
"""Independent check of an E6.5 run, written from experiments/E6.5/E6_5_protocol.md and the plan; the
experiment code of E6.5 is not used. The arrays are rebuilt with the independent check of E14.1.

  A  plan, hashed inputs
  B  alarms per window of some arrays with a scalar integer model
  F  RTL of the checker and of the input sum on random vectors against that model
  S  synthesis of every variant repeated; timing and power read again from the reports
  C  every table from the records, with own intervals

    python experiments/E6.5/independent/e65_check.py --run results/E6.5/<runstamp>
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "E14.1" / "independent"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]
import e141_check as base  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E14_config import E14Config  # noqa: E402
import E14_1_config as p141  # noqa: E402
import E6_5_config as plan_file  # noqa: E402

line, same, read_csv, ss = base.line, base.same, base.read_csv, base.ss


def model(N, A, coef, lim, fq, fu):
    """Scalar integer model of one group: N, A lists over the inferences."""
    band, ref, top = (int(v) for v in lim)
    up = dn = 0
    out = []
    half = 2 ** (fq - fu - 1)
    for r, a in zip(N, A):
        u = r * 2 ** fu - (a * coef + half) // 2 ** (fq - fu)
        up, dn = max(0, up + u - ref), max(0, dn - u - ref)
        hit = abs(u) > band or up > top or dn > top
        out.append(hit)
        if hit:
            up = dn = 0
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    a_ = ap.parse_args()
    t0 = time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    tup = lambda v: tuple(map(tup, v)) if isinstance(v, list) else v  # noqa: E731
    j_ = lambda x: json.loads(json.dumps(x))  # noqa: E731
    e = plan_file.E65Config(**{k: tup(v) for k, v in P["e6_5"].items()})
    line("A plan: rule, faults and variants equal the plan file", 3, int(P["rule"] != plan_file.RULE) + int(P["faults"] != j_(plan_file.FAULTS)) + int(P["variants"] != j_(plan_file.VARIANTS)))
    if not P["smoke"]:
        line("A plan: parameters equal the plan file", 1, int(j_(dataclasses.asdict(plan_file.E65Config())) != P["e6_5"]))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    bad = [k for k, v in cfg["input_sha256"].items() if v is None or not (REPO / k).exists() or sha(REPO / k) != v]
    line("A hashed inputs equal the files now", len(cfg["input_sha256"]), len(bad), note=", ".join(bad))
    src = REPO / "results" / "E14.1" / P["e14_1_run"]
    q141 = json.loads((src / "config.json").read_text(encoding="utf-8"))["plan"]
    e1 = p141.E141Config(**{k: tup(v) for k, v in q141["e14_1"].items()})
    e14 = E14Config(**{k: tup(v) for k, v in q141["e14"].items()})
    grid, FT, todo = q141["t_grid"], P["faults"], P["blocks"]
    ui, pm = [r[0] for r in p141.RULES].index(P["rule"]), p141.STATS.index("pm")
    # B
    net = base.Net()
    blocks = base.choose(net, e14)
    J = np.load(src / "partial" / "prep.npz") if (src / "partial" / "prep.npz").exists() else np.load(run / "partial" / "prep.npz")
    cnt = dict(np.load(run / "records" / "counts.npz"))
    dev, g_ref = base.MODELS[e14.model], E9Config().g_ref
    ages = sorted(set(grid) | {t / 2 for t in grid[1:]})
    rows = {(int(r["block"]), int(r["draw"]), float(r["t_rel"])): r for r in read_csv(run / "codes.csv")}
    for b in sorted({todo[0], todo[-1]}):
        n, r0, c0, cb = blocks[b]
        M = net.matrix(n)
        W, K = (M / np.abs(M).max())[r0:r0 + 128, c0:c0 + cb], cb // 16
        R = dict(np.load(src / "records" / f"block_{b}.npz"))
        q, d = float(R["q"][0]), e1.draws - 1
        st, tp = base.device_states(W, dev, ss(e1.seed_base, 1, b, d), ages, e14, g_ref)
        rf = np.random.default_rng(ss(e1.seed_base, 3, b, d))
        g, i1, j1 = int(rf.integers(K)), int(rf.integers(128)), int(rf.integers(16))
        cx = J[f"Xe{b}"][d].astype(int)
        A = [(int(v) + 64) // 128 for v in cx.sum(axis=1)]
        X = cx / 255.0
        c1, c2, c3 = [0, 0], [0, 0], [0, 0]
        for i, t in enumerate(e.t):
            S, ti = st[ages.index(t)], grid.index(t)
            y = X @ (S[2] - S[3])
            D, k = base.to_code(y[:, :cb], q, 8), base.to_code(y[:, cb:], q / 4, 10)
            unit = q / 16
            p_code = np.round(R["p_m"] * 255).sum() / 128
            coef = [int(np.round(v / unit / p_code * 2 ** e.fq)) for v in R["P"][0, 1, 0, 0, ti, d]]
            s = R["s0"][pm, 0, 0, d] * R["rho"][pm, 0, 0, ti] / unit * 2 ** e.fu
            lim = [int(np.round(v * s)) for v in (R["theta0"][ui, 1, 0, 0, d], 0.35, R["theta0"][ui, 0, 0, 0, d])]
            r = rows[(b, d, t)]
            mine = [max(abs(v) for v in coef)] + lim + [max(A)]
            c3[0] += 5
            c3[1] += sum(x != int(r[c]) for x, c in zip(mine, ("coef_abs_max", "band", "reference", "cusum", "amp_max")))
            Nh = 4 * k - D.reshape(len(D), K, 16).sum(axis=2)
            for kk in range(K):
                w = np.array(model(Nh[:, kk].tolist(), A, coef[kk], lim, e.fq, e.fu)).reshape(-1, 100).sum(axis=1)
                c1[0] += w.size
                c1[1] += int((w != cnt[f"ev_{b}"][i, d, :, kk]).sum())
            for fi, f in enumerate(FT):
                Dg, kg = D[:, 16 * g:16 * g + 16].copy(), k[:, g].copy()
                if f.startswith("adc"):
                    Dg[:, j1] = base.force_bit(Dg[:, j1], int(f[4]), int(f[6]))
                elif f == "data_line_open":
                    c_ = 16 * g + j1
                    Dg[:, j1] = base.to_code(X @ (-S[3][:, c_] if (b + d) % 2 == 0 else S[2][:, c_]), q, 8)
                else:
                    pos = S[2][:, cb + g].copy()
                    pos[i1] = 1.0 if tp[i1, cb + g] - 0.05 < 1 - tp[i1, cb + g] else 0.05
                    kg = base.to_code(X @ (pos - S[3][:, cb + g]), q / 4, 10)
                w = np.array(model((4 * kg - Dg.sum(axis=1)).tolist(), A, coef[g], lim, e.fq, e.fu)).reshape(-1, 100).sum(axis=1)
                c2[0] += w.size
                c2[1] += int((w != cnt[f"ft_{b}"][fi, i, d]).sum())
        line(f"B block {b} draw {d}: coefficients, limits, largest mean input code", *c3)
        line(f"B block {b} draw {d}: alarms per window, fault-free", *c1)
        line(f"B block {b} draw {d}: alarms per window with a fault", *c2)
    # F: random vectors
    fpr = read_csv(run / "fpr.csv")
    kd = int(fpr[0]["k_decision"])
    if shutil.which("iverilog"):
        rng = np.random.default_rng(5)
        nc, ni = 3, 300
        fc, fx, fv, n_alarm = [], [], [], 0
        h = lambda v, w: int(v) % (1 << w)  # noqa: E731
        for c in range(nc):
            coef = rng.integers(-2 ** (e.wq - 1), 2 ** (e.wq - 1), 8) // (1 if c == 0 else 8)
            lim = [int(rng.integers(300, 1000)), int(rng.integers(5, 60)), int(rng.integers(300, 1000))]
            fc += [f"{h(v, e.wq):x}" for v in coef] + [f"{(lim[0] * 2 ** e.wt + lim[1]) * 2 ** e.wt + lim[2]:x}"]
            amp_hi = 256 if c == 0 else 60
            cx = rng.integers(0, amp_hi, (ni, 128))
            A = [(int(v) + 64) // 128 for v in cx.sum(axis=1)]
            span = 128 if c == 0 else 12
            D, k = rng.integers(-span, span, (ni, 8, 16)), rng.integers(-span * 4, span * 4, (ni, 8)) // (1 if c == 0 else 2)
            N = 4 * k - D.sum(axis=2)
            al = np.array([model(N[:, g].tolist(), A, int(coef[g]), lim, e.fq, e.fu) for g in range(8)]).T
            n_alarm += int(al.sum())
            for i in range(ni):
                fx += [f"{sum(int(cx[i, 8 * z + y]) * 256 ** y for y in range(8)):x}" for z in range(16)]
                w = (i + 1) // 100
                for g in range(8):
                    rep = int(w > 0 and al[(w - 1) * 100:w * 100, g].sum() >= kd)
                    y = sum(h(D[i, g, q_], 8) * 256 ** q_ for q_ in range(16))
                    fv.append(f"{((rep * 2 + int(al[i, g])) * 2 ** 10 + h(k[i, g], 10)) * 2 ** 128 + y:x}")
        with tempfile.TemporaryDirectory() as td:
            for f, v in (("coef.hex", fc), ("x.hex", fx), ("vec.hex", fv)):
                (Path(td) / f).write_text("\n".join(v) + "\n", encoding="utf-8")
            r = subprocess.run(["iverilog", "-g2005-sv", "-o", f"{td}/sim", f"-DNCASE={nc}", f"-DNINF={ni}", f"-Ptb_probe_checker.KDEC={kd}",
                                str(REPO / "tb/E6.5/tb_probe_checker.v"), str(REPO / "rtl/E6.5/probe_checker.v"), str(REPO / "rtl/E6.5/input_sum.v")],
                               capture_output=True, text=True)
            o = subprocess.run(["vvp", f"{td}/sim"], cwd=td, capture_output=True, text=True).stdout if r.returncode == 0 else r.stderr
        m = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", o)
        line(f"F RTL on random vectors against the scalar model ({n_alarm} alarms)", int(m.group(2)) if m else nc * ni * 8, int(m.group(1)) if m else nc * ni * 8)
    m = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", (run / "rtl" / "sim.txt").read_text(encoding="utf-8"))
    line("F the run's own simulation reports no mismatch", int(m.group(2)), int(m.group(1)))
    # S
    area = json.loads((run / "area.json").read_text(encoding="utf-8"))
    ex, gt = [], []
    for tag, v in area.items():
        txt = (run / "synth" / f"sta_{tag}.txt").read_text(encoding="utf-8") if (run / "synth" / f"sta_{tag}.txt").exists() else ""
        sl = [ln.split()[-1] for ln in txt.splitlines() if ln.startswith("worst slack")]
        pw = [ln.split()[4] for ln in txt.splitlines() if ln.startswith("Total ")]
        if sl:
            ex += [float(sl[-1]), 1000 / (e.clock_ns - float(sl[-1])), 1000 * float(pw[-1])]
            gt += [v["worst_slack_ns"], v["fmax_mhz"], v["power_mw"]]
        if shutil.which("yosys"):
            ys = (run / "synth" / f"{tag}.ys").read_text(encoding="utf-8")
            with tempfile.TemporaryDirectory() as td:
                ys = re.sub(r"write_verilog -noattr \S+", f"write_verilog -noattr {td}/o.v", ys)
                (Path(td) / "s.ys").write_text(ys, encoding="utf-8")
                subprocess.run(["yosys", "-q", "-s", f"{td}/s.ys", "-l", f"{td}/l"], cwd=REPO, capture_output=True, text=True)
                lg = (Path(td) / "l").read_text(encoding="utf-8")
                net_same = (Path(td) / "o.v").read_text(encoding="utf-8") == (run / "synth" / f"{tag}.v").read_text(encoding="utf-8")
            ex += [int(re.findall(r"Number of cells:\s+(\d+)", lg)[-1]), float(re.findall(r"Chip area for .*?: ([0-9.]+)", lg)[-1]),
                   float(re.findall(r"Chip area for .*?: ([0-9.]+)", lg)[-1]) / 3.7536, 1]
            gt += [v["cells"], v["area_um2"], v["GE"], int(net_same)]
    same("S cells, area, netlist, slack, power of every variant", ex, gt, 1e-9)
    # C
    nb = len(todo)
    idx = np.random.default_rng(ss(e.seed, 11)).integers(0, nb, (e.n_boot, nb))
    ex, gt = [], []
    tail = lambda k, i, kk: [(cnt[f"{k}_{b}"][i] >= kk).mean() for b in todo]  # noqa: E731
    pool = []
    for b in range(len(list((src / "records").glob("block_*.npz")))):
        with np.load(src / "records" / f"block_{b}.npz") as Z:
            pool.append(Z["cal_w"][ui, 0, 0].ravel())
    for i, r in enumerate(fpr):
        den = [cnt[f"ev_{b}"][i].size * 100 for b in todo]
        A = base.ratio([cnt[f"ev_{b}"][i].astype(int).sum() for b in todo], den, idx)
        F = base.ratio([cnt[f"ev_float_{b}"][i].astype(int).sum() for b in todo], den, idx)
        d = [x - y for x, y in zip(A, F)]
        ex += [A[0], *base.bca(A[1], A[0], A[2])[:2], F[0], d[0], *base.bca(d[1], d[0], d[2])[:2], base.first_k(np.concatenate(pool), e.alpha_window)]
        gt += [float(r[c]) for c in ("fpr_checker", "fpr_checker_lo", "fpr_checker_hi", "fpr_float", "difference", "difference_lo", "difference_hi", "k_decision")]
        for k, c in (("ev", "reports_checker"), ("ev_float", "reports_float")):
            ex.append(np.mean(np.concatenate([(cnt[f"{k}_{b}"][i] >= kd).ravel() for b in todo])))
            gt.append(float(r[c]))
    same("C fpr.csv", ex, gt, 1e-9)
    ex, gt = [], []
    for r in read_csv(run / "detection.csv"):
        i, f = e.t.index(float(r["t_rel"])), FT.index(r["fault"])
        k = [base.first_k(np.concatenate([cnt[f"{x}_{b}"][i].ravel() for b in todo]), e.alpha_window) for x in ("ev", "ev_float")]
        v = [base.ratio([(cnt[f"{x}_{b}"][f, i] >= kk).sum() for b in todo], [cnt[f"{x}_{b}"][f, i].size for b in todo], idx) for x, kk in zip(("ft", "ft_float"), k)]
        d = [x - y for x, y in zip(*v)]
        ex += k + [v[0][0], *base.bca(v[0][1], v[0][0], v[0][2])[:2], v[1][0], d[0], *base.bca(d[1], d[0], d[2])[:2]]
        gt += [float(r[c]) for c in ("k_checker", "k_float", "power_checker", "power_lo", "power_hi", "power_float", "difference", "difference_lo", "difference_hi")]
    same("C detection.csv", ex, gt, 1e-9)
    log = (REPO / "logs" / "E6.5" / f"E6.5_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    line("C run log: codes fit, control equals E6.1, G1 to G3 hold", 5, sum(s not in log for s in (
        "every one fits its width: True", "slack 3.028 ns): True", "G1 (RTL equals the integer model): True", "at every age): True", "G3 (setup met at 10 ns): True")))
    base.LINES.append(f"R3 independent check: {'PASS' if not base.FAIL else 'FAIL'}")
    print(base.LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E6.5 run {cfg['runstamp']}\n" + "\n".join(base.LINES) + "\n", encoding="utf-8")
    return 0 if not base.FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
