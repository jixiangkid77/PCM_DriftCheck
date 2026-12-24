#!/usr/bin/env python3
"""Independent check of an E6.6 run, written from experiments/E6.6/E6_6_protocol.md, the RTL headers and
the plan; the experiment code of E6.6, E15.1, E15 and E14 is not used. Inputs and arrays are those of the
independent checks of E14.1, E15 and E15.1.

  A  plan, hashed inputs and files of the run
  B  registers, windows of the integer model and of the float rule, and the self-test of some arrays,
     with a scalar model of the checker written here
  C  RTL against the scalar model on random codes, registers and limits; the register faults of a part
     of the bits simulated again; synthesis repeated
  D  every table from the records and the reports

    python experiments/E6.6/independent/e66_check.py --run results/E6.6/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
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
import E15_config as plan15  # noqa: E402
import E15_1_config as plan151  # noqa: E402
import E6_6_config as plan_file  # noqa: E402
import e141_check as base  # noqa: E402
import e15_check as c15  # noqa: E402
import e151_check as c151  # noqa: E402
from e141_check import bca, line, read_csv, same, ss  # noqa: E402
from e15_check import window_pair  # noqa: E402

NAMES = ("a", "b", "S", "Q", "lim_s", "lim_q", "n", "report", "r1", "amp1", "p1", "p2", "z", "g1", "g2", "g3", "v1", "v2", "v3", "hit", "valid", "g_out")


def scalar(r, amp, a, b, ls, lq):
    """One group: whether a limit is passed at each inference. Widths as in the header of the RTL."""
    out, s, q = [], 0, 0
    for i, (x, m) in enumerate(zip(r, amp)):
        if i % 100 == 0:
            s = q = 0
        z = math.floor((int(x) * a - int(m) * b + 64) / 128)
        z = max(-127, min(127, z))
        s = max(-1023, min(1023, s + z))
        q = min(8191, q + z * z)
        out.append(abs(s) > ls or q > lq)
    return np.array(out)


def registers(s, P, codes):
    mean = sum(int(c) for c in codes) / 128
    return [min(255, round(512 / x)) for x in s], [round(512 / x * p / mean) for x, p in zip(s, P)]


def rebuild(b, d, inp, run, L, e, e15, e151, model, g_ref):
    Z = np.load(run / "records" / "windows.npz")
    m_, f_, t_ = Z[f"model_{b}"][d], Z[f"float_{b}"][d], Z[f"self_test_{b}"][d]
    X, Xe = inp.of("Xl", b, d), inp.of("Xe", b, d)
    Xl = X[:e15.n_learn]
    A = c151.Device(inp.weights(b), Xl, model, e15, ss(e151.seed_base, 1, b, d), g_ref)
    r = np.random.default_rng(ss(e151.seed_base, 3, 1, b, d))
    g, i1, j1 = int(r.integers(A.K)), int(r.integers(128)), int(r.integers(16))
    cells = r.choice(2048, size=8, replace=False)
    site = (g, i1, j1, cells // 16, cells % 16, (b + d) % 2)
    codes = np.round(Xe * 255).astype(int)
    amp, pc = (codes.sum(axis=1) + 64) // 128, np.round(A.p * 255).astype(int)
    ls, lq = math.floor(L[0] * 400), math.floor(L[1] * 1600)
    cnt = [[0, 0] for _ in range(3)]
    for ti, t in enumerate(e.t):
        k = A.renewal(max(t / 2, 1.0), Xl, X[e15.n_learn:], False, A.gen[0])
        S = A.state(t, A.gen[0])
        cd, ck, z = A.out(Xe, S, False, None)
        fk, fs, _ = A.broken(Xe, S, False, z, cd, ck, site)
        sp = c151.spread(k["ms"][plan151.OFFSETS.index("p1")], "shrunk")
        u = A.q / 16
        ra, rb = registers(sp / u, k["p1"] / u, pc)
        fi = [plan15.FAULTS.index(f) for f in plan_file.FAULTS]
        N = np.hstack([4 * ck - A.total(cd), (4 * fk - fs)[:, fi]])
        own = list(range(A.K)) + [g] * len(fi)
        hit = np.stack([scalar(N[:, c], amp, ra[o], rb[o], ls, lq) for c, o in enumerate(own)], axis=1)
        mine = np.stack([hit[i:i + 100].any(axis=0) for i in range(0, len(hit), 100)])
        cnt[0][0], cnt[0][1] = cnt[0][0] + mine.size, cnt[0][1] + int((mine != m_[ti]).sum())
        v = np.hstack([A.after(Xe, ck, A.total(cd), k, None)[1] / sp, A.after(Xe, fk, fs, k, g)[1][:, fi] / sp[g]])
        x, y = window_pair(v)
        ref = np.maximum(x / L[0], np.sqrt(y / L[1])).astype(np.float32) >= 1
        cnt[1][0], cnt[1][1] = cnt[1][0] + ref.size, cnt[1][1] + int((ref != f_[ti]).sum())
        for wi, (kind, share, sign, want) in enumerate(plan_file.SELF_TEST):
            a0 = (int(pc.sum()) + 64) // 128
            a0 = a0 if kind == "mean" else a0 ^ 255
            for gg in range(A.K):
                lev = share * sign * (L[0] if kind == "mean" else math.sqrt(L[1])) * 512
                seq = [int(np.rint(((lev if kind == "mean" or i % 2 == 0 else -lev) + a0 * rb[gg]) / ra[gg])) for i in range(100)]
                ok = scalar(seq, [a0] * 100, ra[gg], rb[gg], ls, lq).any() == want
                cnt[2][0], cnt[2][1] = cnt[2][0] + 1, cnt[2][1] + int(ok != t_[ti][wi, gg])
    for (n, bad), what in zip(cnt, ("windows of the integer model", "windows of the float rule", "self-test")):
        line(f"B block {b} draw {d}: {what}", n, bad)


def sim(top, files, defs, cwd):
    exe = Path(cwd) / "a.out"
    c = subprocess.run(["iverilog", "-g2012", "-o", str(exe), *defs, *[str(REPO / f) for f in files]], capture_output=True, text=True)
    if c.returncode:
        raise RuntimeError(c.stderr[-500:])
    return subprocess.run(["vvp", str(exe)], cwd=cwd, capture_output=True, text=True).stdout


def rtl_random(e):
    """Random codes, registers and limits, three cases of 200 inferences."""
    rng = np.random.default_rng(66)
    hx = lambda v, w: int(v) & ((1 << w) - 1)  # noqa: E731
    fc, fx, fv = [], [], []
    for case in range(3):
        a, b = rng.integers(5, 256, 8), rng.integers(-256, 256, 8)
        ls, lq = int(rng.integers(150, 1023)), int(rng.integers(800, 8191))
        wide = [4, 30, 128][case]
        y, ck = rng.integers(-wide, wide, (200, 8, 16)), rng.integers(-4 * wide, 4 * wide, (200, 8))
        x = rng.integers(0, [40, 120, 256][case], (200, 128))
        amp = (x.sum(axis=1) + 64) // 128
        r = 4 * ck - y.sum(axis=2)
        hit = np.stack([scalar(r[:, k], amp, int(a[k]), int(b[k]), ls, lq) for k in range(8)], axis=1)
        fc += [f"{hx(a[k], 8) << 9 | hx(b[k], 9):x}" for k in range(8)] + [f"{ls << 13 | lq:x}"]
        for i in range(200):
            rep = hit[i // 100 * 100:i + 1].any(axis=0)
            fx += [f"{sum(int(x[i, q + j]) << 8 * j for j in range(8)):x}" for q in range(0, 128, 8)]
            fv += [f"{(int(rep[k]) << 1 | int(hit[i, k])) << 138 | hx(ck[i, k], 10) << 128 | sum(hx(y[i, k, j], 8) << 8 * j for j in range(16)):x}" for k in range(8)]
    with tempfile.TemporaryDirectory() as tmp:
        for n, v in (("coef.hex", fc), ("x.hex", fx), ("vec.hex", fv)):
            (Path(tmp) / n).write_text("\n".join(v) + "\n")
        out = sim("tb_window_checker", ("tb/E6.6/tb_window_checker.v", "rtl/E6.6/window_checker.v", "rtl/E6.5/input_sum.v"), ["-DNCASE=3", "-DNINF=200"], tmp)
    m = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", out)
    line("C RTL against the scalar model on random codes, registers and limits", int(m.group(2)), int(m.group(1)))


def tables(run, e, nb, log):
    Z = np.load(run / "records" / "windows.npz")
    idx = np.random.default_rng(ss(e.seed, 11, nb)).integers(0, nb, (e.n_boot, nb))
    cut = lambda v: (v[1:1 + e.n_boot], v[0], v[1 + e.n_boot:])  # noqa: E731

    def mean(x):                                   # x: whole numbers, 2560 for a share of one
        return np.concatenate([[x.sum() / nb], x[idx].sum(axis=1) / nb, (x.sum() - x) / (nb - 1)]) / 2560
    exp, got, worst = [], [], 0.0
    for r in read_csv(run / "windows.csv"):
        ti = e.t.index(float(r["t_rel"]))
        pick = (lambda v: v[..., :-5]) if r["fault"] == "no fault" else (lambda v, i=plan_file.FAULTS.index(r["fault"]): v[..., v.shape[-1] - 5 + i])
        x, y = (np.array([round(2560 * pick(Z[f"{n}_{x}"][:, ti]).mean()) for x in range(nb)]) for n in ("model", "float"))
        a, b, d = mean(x), mean(y), mean(x - y)
        exp += [a[0], *bca(*cut(a))[:2], b[0], d[0], *bca(*cut(d))[:2]]
        got += [float(r[c]) for c in ("checker", "checker_lo", "checker_hi", "float", "difference", "difference_lo", "difference_hi")]
        worst = max(worst, abs(d[0])) if r["fault"] == "no fault" else worst
    exp, got = np.array(exp), np.array(got)
    line("D windows.csv: shares, differences, intervals", exp.size, int((np.abs(exp - got) > 1e-9).sum()), float(np.abs(exp - got).max()))
    line(f"D G2 as in the log (largest difference {worst:.5f})", 1, int(f"at every age): {worst <= e.g2_rate} (largest {worst:.5f})" not in log))
    txt = [x.split() for x in (run / "registers" / "registers.txt").read_text().splitlines()]
    ref, tab = txt[0], {n: [0] * 7 for n in NAMES}
    for x in txt[1:]:
        t = tab[NAMES[int(x[0])]]
        miss, false = any(p == "1" != q for p, q in zip(ref[6], x[6])), any(p == "0" != q for p, q in zip(ref[5], x[5]))
        found = x[4] != "1"
        for i, v in enumerate((x[3] == "0", True, miss, false, miss or false, found, (miss or false) and not found)):
            t[i] += int(v)
    tab["all"] = [sum(v[i] for v in tab.values()) for i in range(7)]
    rows = read_csv(run / "registers.csv")
    same("D registers.csv", [tab[r["register"]] for r in rows], [[int(r[c]) for c in list(r)[1:]] for r in rows])
    return txt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    t0 = time.time()
    run = Path(a.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    as_tuple = lambda v: tuple(map(as_tuple, v)) if isinstance(v, list) else v  # noqa: E731
    kinds = ((plan_file.E66Config, "e6_6"), (plan151.E151Config, "e15_1"), (plan15.E15Config, "e15"), (E14Config, "e14"))
    e, e151, e15, e14 = (cls(**{x: as_tuple(v) for x, v in P[k].items()}) for cls, k in kinds)
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    line("A plan: faults, blocks to synthesize, self-test, limits equal the plan file", None, int(not (
        P["faults"] == j(plan_file.FAULTS) and P["variants"] == j(plan_file.VARIANTS) and P["self_test"] == j(plan_file.SELF_TEST)
        and P["limits"] == plan_file.LIMITS)))
    if not P["smoke"]:
        line("A plan: parameters equal the plan files", None, int(any(j(dataclasses.asdict(c())) != P[k] for c, k in kinds)))
    inp = {k: v for k, v in cfg["input_sha256"].items() if not (P["smoke"] and k.endswith(".md"))}
    bad = [k for k, v in inp.items() if not same_version(REPO, k, v)]
    line("A hashed inputs of config.json equal the files or a version of them in the history", len(inp), len(bad), note=", ".join(bad))
    if P["smoke"]:
        if not (run / "partial" / "prep_dev.npz").exists():
            (run / "partial" / "prep_dev.npz").symlink_to("prep.npz")
        fresh = c15.Inputs(0, e15, e14, run)
    else:
        src = (REPO / plan_file.LIMITS).parent
        fresh = c151.Fresh(e151, e15, e14, src if (src / "partial" / "prep_fresh.npz").exists() else run, 8)
    nb = len(fresh.blocks)
    r = next(r for r in read_csv(REPO / plan_file.LIMITS) if (r["read"], r["offset"], r["spread"]) == ("state", "p1", "shrunk"))
    L = float(r["running_sum"]), float(r["sum_of_squares"])
    for b, d in ([(0, 0), (nb - 1, 1)] if P["smoke"] else [(4, 0), (30, 2), (nb - 6, 3)]):
        rebuild(b, d, fresh, run, L, e, e15, e151, MODELS[e14.model], E9Config().g_ref)
    log = (REPO / "logs" / "E6.6" / f"E6.6_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    txt = tables(run, e, nb, log)
    if shutil.which("iverilog"):
        rtl_random(e)
        with tempfile.TemporaryDirectory() as tmp:
            for f in (run / "registers").glob("*.hex"):
                shutil.copy(f, tmp)
            sim("tb_registers", ("tb/E6.6/tb_registers.v", "rtl/E6.6/window_checker.v"), [f"-DNTEST={len(plan_file.SELF_TEST)}", f"-DNSTR={e.stuck_inferences}"], tmp)
            again = [x.split() for x in (Path(tmp) / "registers.txt").read_text().splitlines()]
        line("C register faults simulated again", len(txt), sum(x != y for x, y in zip(txt, again)) + abs(len(txt) - len(again)))
        mr = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", (run / "rtl" / "sim.txt").read_text())
        line("C RTL report of the run: no mismatch", int(mr.group(2)), int(mr.group(1)))
        with tempfile.TemporaryDirectory() as tmp:
            out = sim("tb_bit_monitor", ("tb/E6.6/tb_bit_monitor.v", "rtl/E6.6/bit_monitor.v"), [], tmp)
        first = re.search(r"RESULT (\d+) mismatches of (\d+) windows", (run / "rtl" / "monitor.txt").read_text())
        mr = re.search(r"RESULT (\d+) mismatches of (\d+) windows", out)
        line("C monitor of the converter bits simulated again: same report, no mismatch", int(mr.group(2)), int(mr.group(1)) + int(mr.group(0) != first.group(0)))
    area = json.loads((run / "area.json").read_text(encoding="utf-8"))
    n = bad = 0
    for tag, v in area.items():
        t = (run / "synth" / f"{tag}.log").read_text()
        s = (run / "synth" / f"sta_{tag}.txt").read_text()
        cells, um = int(re.findall(r"Number of cells:\s+(\d+)", t)[-1]), float(re.findall(r"Chip area for (?:top )?module .*?: ([0-9.]+)", t)[-1])
        slack, pw = float(re.findall(r"worst slack(?:\s+max)?\s+(-?[0-9.]+)", s)[-1]), float(re.findall(r"^Total\s+\S+\s+\S+\s+\S+\s+(\S+)", s, flags=re.M)[-1])
        x = [cells == v["cells"], abs(um - v["area_um2"]) < 1e-6, abs(um / 3.7536 - v["GE"]) < 1e-6, abs(slack - v["worst_slack_ns"]) < 1e-9,
             abs(pw * 1000 - v["power_mw"]) < 1e-9]
        n, bad = n + len(x), bad + x.count(False)
    line("D area.json against the synthesis and timing reports", n, bad)
    if shutil.which("yosys"):
        n = bad = 0
        with tempfile.TemporaryDirectory() as tmp:
            for tag in area:
                ys = (run / "synth" / f"{tag}.ys").read_text().replace(str((run / "synth" / f"{tag}.v").relative_to(REPO)), f"{tmp}/{tag}.v")
                (Path(tmp) / "x.ys").write_text(ys)
                subprocess.run(["yosys", "-q", "-s", f"{tmp}/x.ys"], cwd=REPO, capture_output=True)
                body = lambda p: re.sub(r"^/\*.*?\*/", "", Path(p).read_text(), flags=re.S)  # noqa: E731
                n, bad = n + 1, bad + int(body(f"{tmp}/{tag}.v") != body(run / "synth" / f"{tag}.v"))
        line("C synthesis repeated: netlists equal", n, bad)
    base.LINES.append(f"R3 independent check: {'PASS' if not base.FAIL else 'FAIL'}")
    print(base.LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E6.6 run {cfg['runstamp']}\n" + "\n".join(base.LINES) + "\n", encoding="utf-8")
    return 0 if not base.FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
