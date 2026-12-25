#!/usr/bin/env python3
"""Independent check of an E6.8 run, written from experiments/E6.8/E6_8_protocol.md and the plan; the experiment code is not
used. Arrays, registers and the scalar model of the checker are those of the check of E6.7.

  A  hashed inputs of the run
  B  self-tests on the sound checkers of three tiles
  C  vectors of the array of one stage built again, and every register fault simulated on them
  D  the tables from the output of the simulator

    python experiments/E6.8/independent/e68_check.py --run results/E6.8/<runstamp> [--e17 results/E17/<runstamp>] [--stage layer4]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / n / "independent") for n in ("E17", "E6.7")]
import e17_check as c17  # noqa: E402
from e17_check import M, line, ss, table  # noqa: E402
from e67_check import NAMES, coefficients, scalar, sim  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402


def values(kind, share, L):
    """z of a window whose sum, sum of squares or one value is the share of the limit, as even as integers allow."""
    goal = {"mean": share * 400 * L[0], "square": share * share * 1600 * L[1], "one": share * 4 * L[2]}[kind]
    if kind == "one":
        return [int(np.rint(goal)) if j == 50 else 0 for j in range(100)]
    out, have = [], 0
    for j in range(1, 101):
        if kind == "mean":
            out.append(int(np.rint(goal * j / 100)) - have)
            have += out[-1]
        else:
            v = math.isqrt(int(goal / 100))
            v += have + (v + 1) ** 2 <= goal / 100 * j
            have += v * v
            out.append(v if j % 2 else -v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    ap.add_argument("--stage", default="layer4")
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e6_8"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    s17, nl, T17 = p17["e17"]["seed_base"], p17["e15"]["n_learn"], p17["e17"]["t"]
    bu = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))["blocks"]["use"]
    su = [b[0].split(".")[0] for b in bu]
    LF = {r["stage"]: [float(r[c]) for c in ("running_sum", "sum_of_squares", "one_inference")] for r in table(r17 / "limits.csv")
          if r["arm"] == p17["main"][0] and r["limits"] == "stage" and r["rule"] == "p1_shrunk"}
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")

    def array(b, c, t):
        ln, r0, c0, cb = bu[b]
        A, U, i = c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, (s17, 1, 1, b, c)), np.load(r17 / "partial" / f"use_{c}.npz"), T17.index(t)
        g_, Xs, x = ss(s17, 2, 1, b, c, i), U[f"store_{i}_{b}"] / 255.0, U[f"use_{i}_{b}"]
        k = A.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], 0.65, g_)
        cd, ck = A.codes(x / 255.0, A.state(t, g_.standard_normal((2,) + A.gp.shape)))
        unit, pc = A.q / 16, np.rint(255 * A.p).astype(int)
        a, b_ = coefficients(np.sqrt((k["ms"]["p1"] + k["ms"]["p1"].mean()) / 2) / unit, k["P"] / unit, pc)
        return A, a, b_, pc, cd.astype(int), ck.astype(int), (x.astype(int).sum(axis=1) + 64) // 128, c17.site(s17, b, c, 128, cb // M)

    def tests(a, b_, pc, st, shares):
        """Per window: mean input code, residuals (inferences x groups), report expected."""
        m, out = (int(pc.sum()) + 64) // 128, []
        for kind, _, sign, want in P["self_test"]:
            amp = 255 - m if kind == "square" else m
            v = [sign * x for x in values(kind, shares[int(want)], LF[st])]
            out.append((amp, [[int(np.rint((z * 256 + amp * b_[g]) / a[g])) for g in range(len(a))] for z in v], want))
        return out
    ints = {s: (math.floor(400 * v[0]), math.floor(1600 * v[1]), math.floor(4 * v[2])) for s, v in LF.items()}
    # B
    n = bad = 0
    rows = table(run / "sound.csv")
    for b, c in ((0, 0), (len(bu) // 2, 0), (len(bu) - 1, e["chips"] - 1)):
        for r in (r for r in rows if (int(r["tile"]), int(r["chip"])) == (b, c)):
            _, a, b_, pc, *_ = array(b, c, float(r["t_rel"]))
            w = tests(a, b_, pc, su[b], (float(r["silent"]), float(r["reported"])))
            ok = [all(bool(np.logical_or(*scalar([x[g] for x in R], [amp] * 100, a[g], b_[g], ints[su[b]])).any()) == want for amp, R, want in w) for g in range(len(a))]
            n, bad = n + 2, bad + (sum(ok) != int(r["passed"])) + (len(a) != int(r["groups"]))
    line("B sound checkers of three tiles: groups that pass each self-test", n, bad)
    # C
    st = a_.stage if a_.stage in su else su[-1]
    A, a, b_, pc, cd, ck, amp, fp = array(su.index(st), 0, e["fault_t"])
    nw, K = 100 * len(P["windows"]), A.K
    r = 4 * ck[:nw] - cd[:nw].reshape(nw, K, M).sum(axis=2)
    rng, at = ss(e["seed"], K), np.arange(K) * M + fp["j1"]
    for i, f in enumerate(P["windows"]):
        if f[:3] == "adc":
            for g in range(K):
                u = cd[100 * i:100 * i + 100, at[g]]
                r[100 * i:100 * i + 100, g] += u - c17.set_bit(u, int(f[4]), int(f[6]))
        if f[:4] == "flip":
            for g, j in enumerate(rng.integers(0, 100, K)):
                v, w = cd[100 * i + j, at[g]] % 256, 2 ** int(f[5])
                v = v - w if v // w % 2 else v + w
                r[100 * i + j, g] += cd[100 * i + j, at[g]] - (v - 256 if v > 127 else v)
    twice = lambda v: list(v) * (8 // K)  # noqa: E731
    hx = lambda v, w: f"{int(v) & ((1 << w) - 1):x}"  # noqa: E731
    W = [x for sh in P["shares"] for x in tests(a, b_, pc, st, sh)]
    L = ints[st]
    files = {"coef.hex": [hx(x << 10 | (y & 1023), 18) for x, y in zip(twice(a), twice(b_))] + [f"{L[2] << 24 | L[0] << 14 | L[1]:x}"],
             "selftest.hex": [hx(x, 13) for _, R, _ in W for row in R for x in twice(row)], "expect.hex": [hx(255 * w[2], 8) for w in W],
             "amp.hex": [hx(w[0], 8) for w in W] + [hx(x, 8) for x in amp[:nw]], "stream.hex": [hx(x, 13) for row in r for x in twice(row)]}
    n = bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, v in files.items():
            (Path(tmp) / name).write_text("\n".join(v) + "\n")
            old = (run / st / name).read_text().split()
            n, bad = n + len(v), bad + sum(x != y for x, y in zip(v, old)) + abs(len(v) - len(old))
        line(f"C {st}: vectors of the array", n, bad)
        sim(("tb/E6.8/tb_registers.v", "rtl/E6.7/window_checker.v"), [f"-DNSET={len(P['shares'])}", f"-DNTEST={len(P['self_test'])}", f"-DNSTR={nw}"], tmp)
        mine, old = (p.read_text().splitlines() for p in (Path(tmp) / "registers.txt", run / st / "registers.txt"))
    line(f"C {st}: every register fault simulated again", len(old), sum(x != y for x, y in zip(mine, old)) + abs(len(mine) - len(old)))
    # D
    reg, lost = {(r["stage"], r["register"]): r for r in table(run / "registers.csv")}, []
    n = bad = 0
    for s in dict.fromkeys(su):
        txt = [x.split() for x in (run / s / "registers.txt").read_text().splitlines()]
        good, tab = txt[0][5], {}
        for x in txt[1:]:
            pairs = [(j // 8, p, q) for j, (p, q) in enumerate(zip(good, x[5])) if p != q]
            miss, false = sorted({P["windows"][j] for j, p, _ in pairs if p == "1"}), sorted({P["windows"][j] for j, p, _ in pairs if p == "0"})
            f = [x[4][::-1][j] != "1" for j in range(len(P["shares"]))]
            v = [x[3] == "0", 1, bool(miss), bool(false), bool(pairs)] + [y for z in f for y in (z, bool(pairs) and not z, bool(miss) and not z)]
            for key in (NAMES[int(x[0])], "all"):
                tab[key] = [p + int(q) for p, q in zip(tab.get(key, [0] * len(v)), v)]
            if pairs and not f[-1]:
                lost.append([s, NAMES[int(x[0])], x[1], x[2], x[3], " ".join(miss), " ".join(false)])
        for key, v in tab.items():
            old = [int(y) for y in list(reg[s, key].values())[2:]]
            n, bad = n + len(v), bad + sum(p != q for p, q in zip(v, old))
    line("D registers.csv", n, bad)
    old = [list(r.values()) for r in table(run / "missed.csv")]
    line("D missed.csv", len(old), sum(x != y for x, y in zip(lost, old)) + abs(len(old) - len(lost)))

    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
