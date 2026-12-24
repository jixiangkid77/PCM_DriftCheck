#!/usr/bin/env python3
"""Independent check of an E6.7 run, written from experiments/E6.7/E6_7_protocol.md, the header of the RTL and the plan; the
experiment code of E6.7, E6.6 and E17 is not used. Arrays are those of the check of E17.

  A  hashed inputs of the run
  B  registers, windows of the integer model and of the float rule, and the self-test of some arrays, with a scalar model
  C  RTL against the scalar model on random codes, registers and limits; register faults simulated again; synthesis repeated
  D  every table from the records and the reports

    python experiments/E6.7/independent/e67_check.py --run results/E6.7/<runstamp> [--e17 results/E17/<runstamp>]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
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
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import M, close, draws, line, ss, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

NAMES = ("a", "b", "S", "Q", "lim_s", "lim_q", "n", "report", "r1", "amp1", "p1", "p2", "z", "g1", "g2", "g3", "v1", "v2", "v3", "hit", "valid", "g_out",
         "lim_z", "g4", "v4", "first", "big")


def scalar(r, amp, a, b, L):
    """One group, inference by inference: whether a window sum, and whether |z|, is past its limit. Widths as in the RTL."""
    two, one, s, q = [], [], 0, 0
    for i, (x, m) in enumerate(zip(r, amp)):
        if i % 100 == 0:
            s = q = 0
        z = max(-127, min(127, (int(x) * a - int(m) * b + 128) // 256))
        s, q = max(-1023, min(1023, s + z)), min(16383, q + z * z)
        two.append(abs(s) > L[0] or q > L[1])
        one.append(abs(z) > L[2])
    return np.array(two), np.array(one)


def coefficients(s, P, codes):
    mean = sum(int(c) for c in codes) / 128
    return [min(255, int(np.rint(1024 / x))) for x in s], [int(np.rint(1024 / x * p / mean)) for x, p in zip(s, P)]


def sim(files, defs, cwd):
    exe = Path(cwd) / "a.out"
    c = subprocess.run(["iverilog", "-g2012", "-o", str(exe), *defs, *[str(REPO / f) for f in files]], capture_output=True, text=True)
    if c.returncode:
        raise RuntimeError(c.stderr[-500:])
    return subprocess.run(["vvp", str(exe)], cwd=cwd, capture_output=True, text=True).stdout


def rtl_random():
    """Random codes, registers and limits, three cases of 200 inferences."""
    rng = np.random.default_rng(67)
    hx = lambda v, w: int(v) & ((1 << w) - 1)  # noqa: E731
    fc, fx, fv = [], [], []
    for case in range(3):
        a, b = rng.integers(5, 256, 8), rng.integers(-512, 512, 8)
        L = int(rng.integers(150, 1023)), int(rng.integers(3000, 16383)), int(rng.integers(20, 127))
        wide = [4, 30, 128][case]
        y, ck, x = rng.integers(-wide, wide, (200, 8, 16)), rng.integers(-4 * wide, 4 * wide, (200, 8)), rng.integers(0, [40, 120, 256][case], (200, 128))
        amp, r = (x.sum(axis=1) + 64) // 128, 4 * ck - y.sum(axis=2)
        hit = np.stack([np.logical_or(*scalar(r[:, k], amp, int(a[k]), int(b[k]), L)) for k in range(8)], axis=1)
        fc += [f"{hx(a[k], 8) << 10 | hx(b[k], 10):x}" for k in range(8)] + [f"{L[2] << 24 | L[0] << 14 | L[1]:x}"]
        for i in range(200):
            rep = hit[i // 100 * 100:i + 1].any(axis=0)
            fx += [f"{sum(int(x[i, q + j]) << 8 * j for j in range(8)):x}" for q in range(0, 128, 8)]
            fv += [f"{(int(rep[k]) << 1 | int(hit[i, k])) << 138 | hx(ck[i, k], 10) << 128 | sum(hx(y[i, k, j], 8) << 8 * j for j in range(16)):x}" for k in range(8)]
    with tempfile.TemporaryDirectory() as tmp:
        for n, v in (("coef.hex", fc), ("x.hex", fx), ("vec.hex", fv)):
            (Path(tmp) / n).write_text("\n".join(v) + "\n")
        out = sim(("tb/E6.7/tb_window_checker.v", "rtl/E6.7/window_checker.v", "rtl/E6.5/input_sum.v"), ["-DNCASE=3", "-DNINF=200"], tmp)
    m = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", out)
    line("C RTL against the scalar model on random codes, registers and limits", int(m.group(2)), int(m.group(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e6_7"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    s17, nl, faults = p17["e17"]["seed_base"], p17["e15"]["n_learn"], P["faults"]
    T = [t for t in e["t"] if t in p17["e17"]["t"]]
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bu = J["blocks"]["use"]
    su, layer, stages = [b[0].split(".")[0] for b in bu], [b[0] for b in bu], [s for s in c17.STAGES if s in {b[0].split(".")[0] for b in bu}]
    LF = {r["stage"]: [float(r[c]) for c in ("running_sum", "sum_of_squares", "one_inference")] for r in table(r17 / "limits.csv")
          if r["arm"] == p17["main"][0] and r["limits"] == "stage" and r["rule"] == "p1_shrunk"}
    LI = {s: (math.floor(400 * v[0]), math.floor(1600 * v[1]), math.floor(4 * v[2])) for s, v in LF.items()}
    line("A limits fit their registers", 3 * len(LI), sum(v[0] >= 1023 or v[1] >= 16383 or v[2] >= 127 for v in LI.values()))
    net, des, Z = c17.Net(), np.load(r17 / "partial" / "design.npz"), np.load(run / "records" / "windows.npz")
    # B
    nb = [[0, 0] for _ in range(3)]
    for b, c in ((0, 0), (len(bu) - 1, min(1, e["chips"] - 1))):
        ln, r0, c0, cb = bu[b]
        A, U, st = c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, (s17, 1, 1, b, c)), np.load(r17 / "partial" / f"use_{c}.npz"), su[b]
        fp, nw = c17.site(s17, b, c, 128, cb // M), 80 if not P["smoke"] else p17["e15"]["eval_runs"][0] * p17["e15"]["eval_runs"][1] // 100
        at = 100 * np.arange(nw) + ss(s17, 5, b, c).integers(0, 100, nw)
        for i, t in enumerate(T):
            k17 = p17["e17"]["t"].index(t)
            g_, Xs, x = ss(s17, 2, 1, b, c, k17), U[f"store_{k17}_{b}"] / 255.0, U[f"use_{k17}_{b}"]
            k = A.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], 0.65, g_)
            S, X = A.state(t, g_.standard_normal((2,) + A.gp.shape)), x / 255.0
            cd, ck = A.codes(X, S)
            sp, unit, pc = np.sqrt((k["ms"]["p1"] + k["ms"]["p1"].mean()) / 2), A.q / 16, np.rint(255 * A.p).astype(int)
            ca, cb_ = coefficients(sp / unit, k["P"] / unit, pc)
            amp = (x.astype(int).sum(axis=1) + 64) // 128
            cols = [(4 * ck[:, g] - cd[:, 16 * g:16 * g + 16].sum(axis=1), g, A.z("p1", X, *A.parts(cd, ck), k, slice(None))[:, g] / sp[g]) for g in range(A.K)]
            for f in faults:
                X_, xc, xs = A.fault(X, S, f, fp, cd, ck, at)
                g = fp["g"]
                cols.append((np.rint((xc - xs)[:, 0] / unit), g, A.z("p1", X_, xc, xs, k, slice(g, g + 1))[:, 0] / sp[g]))
            for j, (N, g, z) in enumerate(cols):
                two, one = scalar(N, amp, ca[g], cb_[g], LI[st])
                w2, w1 = two.reshape(-1, 100).any(axis=1), (two | one).reshape(-1, 100).any(axis=1)
                v = c17.three(z[:, None])[:, 0]
                f2 = (v[:, 0] > LF[st][0]) | (v[:, 1] > LF[st][1])
                for m, (x1, x2, key) in enumerate(((w2, w1, "model"), (f2, f2 | (v[:, 2] > LF[st][2]), "float"))):
                    nb[m][0] += 2 * len(x1)
                    nb[m][1] += int((x1 != Z[f"{key}_{b}"][c, i, 0][:, j]).sum() + (x2 != Z[f"{key}_{b}"][c, i, 1][:, j]).sum())
            a0 = (int(pc.sum()) + 64) // 128
            for w, (kind, share, sign, want) in enumerate(P["self_test"]):
                a1 = 255 - a0 if kind == "square" else a0
                goal = share * (LF[st][0] * 400 if kind == "mean" else share * LF[st][1] * 1600 if kind == "square" else LF[st][2] * 4)
                zs, have = [], 0
                for j in range(100):
                    if kind == "mean":                                        # running sums as near as possible to the line to the goal
                        zs.append(int(np.rint(goal * (j + 1) / 100)) - have)
                        have += zs[-1]
                    elif kind == "square":                                    # the larger magnitude whenever the line allows it
                        v = int(math.sqrt(goal / 100))
                        v += have + (v + 1) ** 2 <= goal / 100 * (j + 1)
                        have += v * v
                        zs.append(v if j % 2 == 0 else -v)
                    else:
                        zs.append(int(np.rint(goal)) if j == 50 else 0)
                zs = [sign * v for v in zs]
                for g in range(A.K):
                    r = [int(np.rint((v * 256 + a1 * cb_[g]) / ca[g])) for v in zs]
                    two, one = scalar(r, [a1] * 100, ca[g], cb_[g], LI[st])
                    nb[2][0] += 1
                    nb[2][1] += int(((two | one).any() == want) != Z[f"self_test_{b}"][c, i][w, g])
    for (n, bad), what in zip(nb, ("windows of the integer model", "windows of the float rule", "self-test")):
        line(f"B two arrays: {what}", n, bad)
    # C
    rtl_random()
    txt = [x.split() for x in (run / "registers" / "registers.txt").read_text().splitlines()]
    with tempfile.TemporaryDirectory() as tmp:
        for f in (run / "registers").glob("*.hex"):
            shutil.copy(f, tmp)
        sim(("tb/E6.7/tb_registers.v", "rtl/E6.7/window_checker.v"), [f"-DNTEST={len(P['self_test'])}", f"-DNSTR={e['stuck_inferences']}"], tmp)
        again = [x.split() for x in (Path(tmp) / "registers.txt").read_text().splitlines()]
    line("C register faults simulated again", len(txt), sum(x != y for x, y in zip(txt, again)) + abs(len(txt) - len(again)))
    m = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", (run / "rtl" / "sim.txt").read_text())
    line("C RTL report of the run: no mismatch", int(m.group(2)), int(m.group(1)))
    # D
    Wt = draws(su, e["n_boot"], e["seed"], 11)
    tw, ck = np.array([J["tiles"][n] / layer.count(n) for n in layer]), {s: float(J["checks"][s]) for s in stages}
    three, su_ = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])], np.array(su)
    mine, old, worst = [], [], 0.0
    for r in table(run / "windows.csv"):
        i, li = T.index(float(r["t_rel"])), int(r["limits"] == "with one inference")
        nf = len(faults)
        pick = slice(None, -nf) if r["fault"] == "no fault" else faults.index(r["fault"]) - nf
        v = [np.array([Z[f"{n}_{b}"][:, i, li][..., pick].mean() for b in range(len(bu))]) for n in ("model", "float")]
        if r["fault"] == "no fault":
            y = [sum(ck[s] * (Wt[:, su_ == s] @ x[su_ == s]) / Wt[:, su_ == s].sum(axis=1) for s in stages) / sum(ck.values()) for x in v]
        else:
            y = [(Wt @ (tw * x)) / (Wt @ tw) for x in v]
        mine += three(y[0]) + [y[1][0]] + three(y[0] - y[1]) + [(v[0] - v[1])[su_ == s].mean() for s in stages]
        old += [float(r[c]) for c in ["checker", "checker_lo", "checker_hi", "float", "difference", "difference_lo", "difference_hi"] + [f"difference_{s}" for s in stages]]
        worst = max(worst, abs(y[0][0] - y[1][0])) if r["fault"] == "no fault" else worst
    close("D windows.csv: shares, differences, intervals", mine, old)
    log = (REPO / "logs" / "E6.7" / f"E6.7_{run.name}.log").read_text(encoding="utf-8")
    line(f"D G2 as in the log (largest difference {worst:.5f})", 1, int(f"at every age): {worst <= e['g2_rate']} (largest {worst:.5f})" not in log))
    ref, tab = txt[0], {n: [0] * 7 for n in NAMES}
    for x in txt[1:]:
        miss, false = any(p == "1" != q for p, q in zip(ref[6], x[6])), any(p == "0" != q for p, q in zip(ref[5], x[5]))
        bad, found = miss or false, x[4] != "1"
        for i, v in enumerate((x[3] == "0", True, miss, false, bad, found, bad and not found)):
            tab[NAMES[int(x[0])]][i] += int(v)
    tab["all"] = [sum(v[i] for v in tab.values()) for i in range(7)]
    rows = table(run / "registers.csv")
    close("D registers.csv", [tab[r["register"]] for r in rows], [[int(r[c]) for c in list(r)[1:]] for r in rows])
    area = json.loads((run / "area.json").read_text(encoding="utf-8"))
    n = bad = 0
    for tag, v in area.items():
        t, s = (run / "synth" / f"{tag}.log").read_text(), (run / "synth" / f"sta_{tag}.txt").read_text()
        x = [int(re.findall(r"Number of cells:\s+(\d+)", t)[-1]) == v["cells"], abs(float(re.findall(r"Chip area for (?:top )?module .*?: ([0-9.]+)", t)[-1]) / 3.7536 - v["GE"]) < 1e-6,
             abs(float(re.findall(r"worst slack(?:\s+max)?\s+(-?[0-9.]+)", s)[-1]) - v["worst_slack_ns"]) < 1e-9]
        n, bad = n + 3, bad + x.count(False)
    line("D area.json against the synthesis and timing reports", n, bad)
    n = bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for tag in area:
            ys = (run / "synth" / f"{tag}.ys").read_text().replace(str((run / "synth" / f"{tag}.v").relative_to(REPO)), f"{tmp}/{tag}.v")
            (Path(tmp) / "x.ys").write_text(ys)
            subprocess.run(["yosys", "-q", "-s", f"{tmp}/x.ys"], cwd=REPO, capture_output=True)
            body = lambda p: re.sub(r"^/\*.*?\*/", "", Path(p).read_text(), flags=re.S)  # noqa: E731
            n, bad = n + 1, bad + int(body(f"{tmp}/{tag}.v") != body(run / "synth" / f"{tag}.v"))
    line("C synthesis repeated: netlists equal", n, bad)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
