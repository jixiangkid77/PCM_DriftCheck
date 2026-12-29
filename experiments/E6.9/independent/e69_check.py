#!/usr/bin/env python3
"""Independent check of an E6.9 run, written from experiments/E6.9/E6_9_protocol.md, the header of the RTL and the plan; the experiment code of
E6.9 and E6.7 is not used. Arrays are those of the checks of E17 and E18, windows of the self-tests those of the check of E6.8.

  A  hashed inputs of the run; limits and their codes
  B  coefficients, windows of the integer model and of the float rule and both self-tests of three arrays of each network, with a scalar model
  C  RTL against the scalar model on random codes, signs, coefficients and limits; vectors and register faults of --parts simulated again;
     synthesis repeated
  D  every table from the records and the reports

    python experiments/E6.9/independent/e69_check.py --run results/E6.9/<runstamp> [--parts resnet_layer1 vit_fc2]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / n / "independent") for n in ("E17", "E17.2", "E18", "E6.7", "E6.8")]
import e17_check as c17  # noqa: E402
import e18_check as c18  # noqa: E402
from e17_check import M, close, line, ss, table  # noqa: E402
from e67_check import NAMES, sim  # noqa: E402
from e68_check import values  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

RES, STAGES, KINDS = REPO / "results", ("layer1", "layer2", "layer3", "layer4"), ("qkv", "proj", "fc1", "fc2")


def scalar(r, amp, a, b, L):
    """One group, inference by inference: whether a window sum, and whether |z|, is past its limit. Widths as in the header of the RTL."""
    two, one, s, q = [], [], 0, 0
    for i, (x, m) in enumerate(zip(r, amp)):
        if i % 100 == 0:
            s = q = 0
        z = max(-127, min(127, (int(x) * a - int(m) * b + 128) // 256))
        s, q = max(-2047, min(2047, s + z)), min(32767, q + z * z)
        two.append(abs(s) > L[0] or q > L[1])
        one.append(abs(z) > L[2])
    return np.array(two), np.array(one)


def codes(L):
    return math.floor(400 * L[0]), math.floor(1600 * L[1]), 127 if L[2] is None else min(127, math.floor(4 * L[2]))


def coefficients(s, P, mean):
    return [min(255, int(np.rint(1024 / x))) for x in s], [int(np.rint(1024 / x * p / mean)) for x, p in zip(s, P)]


class Resnet:
    """Tiles of the ResNet-18 on the chips 8 to 23, from the draws and the stored codes."""

    def __init__(self, P):
        self.r17 = RES / "E17" / P["runs"]["E17"]
        self.p17 = json.loads((self.r17 / "config.json").read_text(encoding="utf-8"))["plan"]
        J = json.loads((self.r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
        self.blocks, self.net, self.des = J["blocks"]["use"], c17.Net(), np.load(self.r17 / "partial" / "design.npz")
        self.part, self.layer = [b[0].split(".")[0] for b in self.blocks], [b[0] for b in self.blocks]
        self.weight = np.array([J["tiles"][n] / self.layer.count(n) for n in self.layer])
        self.checks, self.parts, self.runs = {s: float(v) for s, v in J["checks"].items() if s in STAGES}, STAGES, [RES / k / P["runs"][k] for k in ("E17.2", "E17.6")]

    def array(self, b, c, ages, faults):
        """Per age what the checker is given, and the statistic of the float rule: columns of the healthy groups, then one per fault."""
        run, d = self.runs[c >= 16], c - (16 if c >= 16 else 8)
        (ln, r0, c0, cb), seed, nl, T17 = self.blocks[b], self.p17["e17"]["seed_base"], self.p17["e15"]["n_learn"], self.p17["e17"]["t"]
        A = c17.Tile(self.net.V[ln][r0:r0 + 128, c0:c0 + cb], self.des[f"use{b}"] / 255.0, (seed, 1, 1, b, c))
        U, z, fp = np.load(run / "partial" / f"chip_{c}.npz"), np.load(run / "records" / f"tile_{b}.npz"), c17.site(seed, b, c, 128, cb // M)
        ms0, unit, p = z["ms"][1, 0, d], A.q / 16, np.rint(255 * A.p).astype(int)
        at = 100 * np.arange(80) + ss(seed, 5, b, c).integers(0, 100, 80)
        for t in ages:
            i = T17.index(t)
            g_, Xs, x = ss(seed, 2, 1, b, c, i), U[f"store_{i}_{b}"] / 255.0, U[f"use_{i}_{b}"].astype(int)
            k = A.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], 0.65, g_)
            S, X = A.state(t, g_.standard_normal((2,) + A.gp.shape)), x / 255.0
            cd, ck = A.codes(X, S)
            w = np.sqrt((ms0 + ms0.mean()) / 2) * z["rho"][1, 1, i, d]
            N, u = [4 * ck - cd.reshape(len(cd), A.K, M).sum(axis=2)], [A.z("p1", X, *A.parts(cd, ck), k, slice(None)) / w]
            for f in faults:
                X_, y, s = A.fault(X, S, f, fp, cd, ck, at)
                g = fp["g"]
                N.append(np.rint((y - s) / unit))
                u.append(A.z("p1", X_, y, s, k, slice(g, g + 1)) / w[g])
            yield {"t": t, "s": w / unit, "P": k["P"] / unit, "p": p, "x": x, "cd": cd.astype(int), "ck": ck.astype(int), "g": fp["g"], "j1": fp["j1"], "N": np.concatenate(N, axis=1).astype(int), "u": np.concatenate(u, axis=1)}


class Transformer:
    def __init__(self, P):
        self.R = c18.Run(RES / "E18" / P["runs"]["E18"])
        self.net, self.D = c18.Net(self.R), self.R.design()
        self.blocks, self.layer = self.net.tiles[1], [b[0] for b in self.net.tiles[1]]
        self.part, self.parts = [n.rsplit(".", 1)[1] for n in self.layer], KINDS
        self.weight = np.array([self.net.count[n] / self.layer.count(n) for n in self.layer])
        size = {n: v.shape for n, v in self.net.V.items() if n.startswith("blocks")}
        self.checks = {k: float(sum(math.ceil(a / 128) * math.ceil(b / 16) * 65 for n, (a, b) in size.items() if n.endswith("." + k))) for k in KINDS}

    def array(self, b, c, ages, faults):
        A, z = c18.Tile(self.net, 1, b, c), self.R.record(1, b)
        n, r, k = self.blocks[b]
        q, p = float(self.D[f"{n}.step"][r // 128, k]), self.D[f"{n}.probe"][r:r + 128].astype(int)
        ms0, at, a_ = z["ms"][0, 0, c], c17.site(self.R.seed, b, c, 128, 8), np.sign(p) / np.abs(p).sum()
        for t in ages:
            i = self.R.T.index(t)
            (S1, _, S3), e = A.states(i, 0.65)
            x = self.R.partial(1, c, f"use_{i}_{b}").astype(int)
            X = x / 127.0
            P, *_ = A.whole((p / 127.0)[None] @ S1, q)
            N, cd, ck, _ = A.whole(X @ S3, q)
            w, a = np.sqrt((ms0 + ms0.mean()) / 2) * z["rho"][0, i, c] * 16 / q, x @ a_
            cols = [N] + [A.fault(X, t, e, f, at, cd, ck, q)[0][:, None] for f in faults]
            u = [(N - a[:, None] * P) / w] + [(v - a[:, None] * P[0, at["g"]]) / w[at["g"]] for v in cols[1:]]
            yield {"t": t, "s": w, "P": P[0], "p": p, "x": x, "cd": cd.astype(int), "ck": ck.astype(int), "g": at["g"], "j1": at["j1"], "N": np.rint(np.concatenate(cols, axis=1)).astype(int), "u": np.concatenate(u, axis=1)}


def mean_code(x, p):
    return [(sum(-int(v) if n else int(v) for v, n in zip(row, neg)) + 64) // 128 for neg in [p < 0] for row in x]


def tests(P, a, b, p, L, shares):
    """Per window of a self-test: mean input code, residuals (inferences x groups), report expected."""
    m, out = (int(np.abs(p).sum()) + 64) // 128, []
    for kind, past, sign in P["self_test"]:
        if kind == "one" and L[2] is None:
            continue
        amp = -1 - m if kind == "square" else m
        v = [sign * x for x in values(kind, shares[past], (*L[:2], L[2] or 0.0))]
        out.append((amp, [[max(-4095, min(4095, int(np.rint((z * 256 + amp * b[g]) / a[g])))) for g in range(len(a))] for z in v], bool(past)))
    return out


def three(u):
    z = u.reshape(-1, 100, u.shape[1])
    return np.abs(z.cumsum(axis=1)).max(axis=1) / 100, (z * z).mean(axis=1), np.abs(z).max(axis=1)


def rtl_random():
    """Random codes, signs, coefficients and limits, six cases of 200 inferences."""
    rng = np.random.default_rng(69)
    hx = lambda v, w: int(v) & ((1 << w) - 1)  # noqa: E731
    fc, fg, fx, fv, past = [], [], [], [], 0
    for case in range(6):
        signed = case % 2 == 1
        a, b = rng.integers(5, 256, 8), rng.integers(-1024, 1024, 8)
        L = int(rng.integers(150, 2047)), int(rng.integers(3000, 32767)), int(rng.integers(20, 128))
        wide = [4, 4, 30, 30, 128, 128][case]
        y, ck = rng.integers(-wide, wide, (200, 8, 16)), rng.integers(-4 * wide, 4 * wide, (200, 8))
        x, neg = rng.integers(-127, 128, (200, 128)) if signed else rng.integers(0, 256, (200, 128)), rng.integers(0, 2, 128) * signed
        if case == 5:                                                         # largest sums of both signs
            x[:100], x[100:] = 127 * (1 - 2 * neg), -127 * (1 - 2 * neg)
        if case == 4:
            x[:100] = 255
        amp, r = (np.where(neg, -x, x).sum(axis=1) + 64) // 128, 4 * ck - y.sum(axis=2)
        hit = np.stack([np.logical_or(*scalar(r[:, k], amp, int(a[k]), int(b[k]), L)) for k in range(8)], axis=1)
        past += int(hit.sum())
        fc += [f"{hx(a[k], 8) << 11 | hx(b[k], 11):x}" for k in range(8)] + [f"{L[2] << 26 | L[0] << 15 | L[1]:x}"]
        fg += [f"{sum(int(neg[q + j]) << j for j in range(8)):x}" for q in range(0, 128, 8)]
        for i in range(200):
            rep = hit[i // 100 * 100:i + 1].any(axis=0)
            fx += [f"{sum(hx(x[i, q + j], 9) << 9 * j for j in range(8)):x}" for q in range(0, 128, 8)]
            fv += [f"{(int(rep[k]) << 1 | int(hit[i, k])) << 138 | hx(ck[i, k], 10) << 128 | sum(hx(y[i, k, j], 8) << 8 * j for j in range(16)):x}" for k in range(8)]
    with tempfile.TemporaryDirectory() as tmp:
        for n, v in (("coef", fc), ("neg", fg), ("x", fx), ("vec", fv)):
            (Path(tmp) / f"{n}.hex").write_text("\n".join(v) + "\n")
        out = sim(("tb/E6.9/tb_window_checker.v", "rtl/E6.9/window_checker.v", "rtl/E6.9/input_sum.v"), ["-DNCASE=6", "-DNINF=200"], tmp)
    m = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", out)
    line(f"C RTL against the scalar model on random codes, signs, coefficients and limits ({past} past a limit)", int(m.group(2)), int(m.group(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--parts", nargs="*", default=["resnet_layer1", "vit_fc2"])
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e6_9"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]), sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    nets = {"resnet": Resnet(P), "vit": Transformer(P)}
    q9 = {r["stage"]: r for r in table(RES / "E12.9" / P["runs"]["E12.9"] / "limits.csv")}
    L = {("resnet", s): tuple(float(q9[s][k]) for k in ("quarter_sum", "quarter_squares", "quarter_one")) for s in STAGES}
    v18 = {(r["kind"], r["sum"]): float(r["limit"]) for r in table(RES / "E18" / P["runs"]["E18"] / "limits.csv") if r["limits"] == "quarter" and r["centre"] == "probe"}
    L |= {("vit", k): (v18[k, "running_sum"], v18[k, "sum_of_squares"], None) for k in KINDS}
    n = bad = 0
    for r in table(run / "limits.csv"):
        k = r["network"], r["part"]
        want = [L[k][0], L[k][1], "" if L[k][2] is None else L[k][2], *codes(L[k]), int(codes(L[k])[0] < 2047 and codes(L[k])[1] < 32767), int(codes(L[k])[0] < 1023 and codes(L[k])[1] < 16383)]
        have = [r[c] if r[c] == "" else float(r[c]) for c in ("running_sum", "sum_of_squares", "one_inference", "code_sum", "code_squares", "code_one", "fits", "fits_E6.7")]
        n, bad = n + 8, bad + sum(x != y for x, y in zip(want, have))
    line("A limits.csv", n, bad)
    # B
    Z = {k: {b: np.load(run / "records" / f"{k}_{b}.npz") for b in range(len(N.blocks)) if (run / "records" / f"{k}_{b}.npz").exists()} for k, N in nets.items()}
    nb = [[0, 0] for _ in range(4)]
    for k, N in nets.items():
        ids, chips = sorted(Z[k]), e["chips"] if k == "resnet" else e["vit_chips"]
        for b, d in ((ids[0], 0), (ids[len(ids) // 2], chips // 2), (ids[-1], chips - 1)):
            c, LI, l_ = d + (e["first_chip"] if k == "resnet" else 0), codes(L[k, N.part[b]]), L[k, N.part[b]]
            for i, r in enumerate(N.array(b, c, e["t"], P["faults"][k])):
                a, co = coefficients(r["s"], r["P"], np.abs(r["p"]).sum() / 128)
                amp, K, v = mean_code(r["x"], r["p"]), len(a), three(r["u"])
                fl = (v[0] > l_[0]) | (v[1] > l_[1])
                f1 = fl if l_[2] is None else fl | (v[2] > l_[2])
                for j in range(r["N"].shape[1]):
                    g = j if j < K else r["g"]
                    two, one = scalar(r["N"][:, j], amp, a[g], co[g], LI)
                    m = [x.reshape(-1, 100).any(axis=1) for x in (two, two | one)]
                    nb[0] = [nb[0][0] + 160, nb[0][1] + sum(int((x != y).sum()) for x, y in zip(m, Z[k][b]["model"][d, i][..., j]))]
                    nb[1] = [nb[1][0] + 160, nb[1][1] + sum(int((x[:, j] != y).sum()) for x, y in zip((fl, f1), Z[k][b]["float"][d, i][..., j]))]
                for si, sh in enumerate(P["shares"]):
                    w = tests(P, a, co, r["p"], l_, sh)
                    ok = [all(bool(np.logical_or(*scalar([x[g] for x in R], [m_] * 100, a[g], co[g], LI)).any()) == want for m_, R, want in w) for g in range(K)]
                    nb[2] = [nb[2][0] + K, nb[2][1] + sum(x != y for x, y in zip(ok, Z[k][b]["self_test"][d, i, si]))]
                row = Z[k][b]["codes"][d * len(e["t"]) + i]
                want = [c, r["t"], r["s"].min(), r["s"].max(), max(a), max(abs(x) for x in co), min(amp), max(amp), (int(np.abs(r["p"]).sum()) + 64) // 128, np.abs(r["N"]).max(), (r["p"] < 0).sum(), K]
                nb[3] = [nb[3][0] + 12, nb[3][1] + int((np.abs(np.array(want, float) - row[:12]) > 1e-9 * np.abs(row[:12])).sum())]
    for (n, bad), what in zip(nb, ("windows of the integer model", "windows of the float rule", "groups in the self-tests", "coefficients and ranges")):
        line(f"B three arrays of each network: {what}", n, bad)
    # C
    rtl_random()
    m = re.search(r"RESULT (\d+) mismatches of (\d+) vectors", (run / "rtl" / "sim.txt").read_text())
    line("C RTL report of the run: no mismatch", int(m.group(2)), int(m.group(1)))
    hx = lambda v, w: f"{int(v) & ((1 << w) - 1):x}"  # noqa: E731
    for name in a_.parts:
        k, part = name.split("_")
        N, old = nets[k], run / "registers" / name
        if not old.exists():
            continue
        b, c = N.part.index(part), e["first_chip"] if k == "resnet" else 0
        r = next(iter(N.array(b, c, [e["rtl_t"]], [])))
        a, co = coefficients(r["s"], r["P"], np.abs(r["p"]).sum() / 128)
        nw, K = 100 * len(P["windows"]), len(a)
        R, rng, at = r["N"][:nw].copy(), ss(e["seed"], K), np.arange(K) * M + r["j1"]
        for i, f in enumerate(P["windows"]):
            if f[:3] == "adc":
                for g in range(K):
                    u = r["cd"][100 * i:100 * i + 100, at[g]]
                    R[100 * i:100 * i + 100, g] += u - c17.set_bit(u, int(f[4]), int(f[6]))
            if f[:4] == "flip":
                for g, j in enumerate(rng.integers(0, 100, K)):
                    v = r["cd"][100 * i + j, at[g]] % 256
                    v = v - 128 if v > 127 else v + 128
                    R[100 * i + j, g] += r["cd"][100 * i + j, at[g]] - (v - 256 if v > 127 else v)
        twice, LI = lambda v: list(v) * (8 // K), codes(L[k, part])  # noqa: E731,B023
        W = [x for sh in P["shares"] for x in tests(P, a, co, r["p"], L[k, part], sh)]
        files = {"coef": [f"{int(x) << 11 | (int(y) & 2047):x}" for x, y in zip(twice(a), twice(co))] + [f"{LI[2] << 26 | LI[0] << 15 | LI[1]:x}"], "selftest": [hx(x, 13) for _, q, _ in W for row in q for x in twice(row)],
                 "expect": [hx(255 * w[2], 8) for w in W], "amp": [hx(w[0], 9) for w in W] + [hx(x, 9) for x in mean_code(r["x"][:nw], r["p"])], "stream": [hx(x, 13) for row in R for x in twice(row)]}
        n = bad = 0
        with tempfile.TemporaryDirectory() as tmp:
            for f, v in files.items():
                (Path(tmp) / f"{f}.hex").write_text("\n".join(v) + "\n")
                w = (old / f"{f}.hex").read_text().split()
                n, bad = n + len(v), bad + sum(x != y for x, y in zip(v, w)) + abs(len(v) - len(w))
            line(f"C {name}: vectors of the array", n, bad)
            sim(("tb/E6.9/tb_registers.v", "rtl/E6.9/window_checker.v"), [f"-DNSET={len(P['shares'])}", f"-DNTEST={len(W) // len(P['shares'])}", f"-DNSTR={nw}"], tmp)
            mine, w = (p.read_text().splitlines() for p in (Path(tmp) / "registers.txt", old / "registers.txt"))
        line(f"C {name}: every register fault simulated again", len(w), sum(x != y for x, y in zip(mine, w)) + abs(len(mine) - len(w)))
        rep = [np.logical_or(*scalar(R[:, g], mean_code(r["x"][:nw], r["p"]), a[g], co[g], LI)).reshape(-1, 100).any(axis=1) for g in range(K)]
        line(f"C {name}: reports without a register fault", 8 * len(P["windows"]), sum(x != y for x, y in zip(w[0].split()[5], "".join("1" if x else "0" for row in np.array(twice(rep)).T for x in row[::-1]))))
    area, n, bad = json.loads((run / "area.json").read_text(encoding="utf-8")), 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for tag, v in area.items():
            t, s = (run / "synth" / f"{tag}.log").read_text(), (run / "synth" / f"sta_{tag}.txt").read_text()
            x = [int(re.findall(r"Number of cells:\s+(\d+)", t)[-1]) == v["cells"], abs(float(re.findall(r"Chip area for (?:top )?module .*?: ([0-9.]+)", t)[-1]) / 3.7536 - v["GE"]) < 1e-6,
                 abs(float(re.findall(r"worst slack(?:\s+max)?\s+(-?[0-9.]+)", s)[-1]) - v["worst_slack_ns"]) < 1e-9, abs(1000 / (e["clock_ns"] - v["worst_slack_ns"]) - v["fmax_mhz"]) < 1e-6]
            (Path(tmp) / "x.ys").write_text((run / "synth" / f"{tag}.ys").read_text().replace(str((run / "synth" / f"{tag}.v").relative_to(REPO)), f"{tmp}/{tag}.v"))
            subprocess.run(["yosys", "-q", "-s", f"{tmp}/x.ys"], cwd=REPO, capture_output=True)
            body = lambda p: re.sub(r"^/\*.*?\*/", "", Path(p).read_text(), flags=re.S)  # noqa: E731
            x.append(body(f"{tmp}/{tag}.v") == body(run / "synth" / f"{tag}.v"))
            n, bad = n + 5, bad + x.count(False)
    line("C area.json against the reports, and the netlists of the synthesis repeated", n, bad)
    # D
    log, worst, lost = (REPO / "logs" / "E6.9" / f"E6.9_{run.name}.log").read_text(encoding="utf-8"), {}, []
    mine, old, cs = [], [], []
    for ni, (k, N) in enumerate(nets.items()):
        ids, faults = sorted(Z[k]), P["faults"][k]
        su = np.array([N.part[b] for b in ids])
        layer = [N.layer[b] for b in ids]
        parts, count = [p for p in N.parts if p in su], {n: N.weight[N.layer.index(n)] * N.layer.count(n) for n in set(layer)}
        tw, ck, W = np.array([count[n] / layer.count(n) for n in layer]), np.array([N.checks[p] for p in parts]), c17.draws(list(su), e["n_boot"], e["seed"], 11, ni)
        for r in (r for r in table(run / "windows.csv") if r["network"] == k):
            i, li = e["t"].index(float(r["t_rel"])), int(r["limits"] == "with one inference")
            pick = slice(None, -len(faults)) if r["fault"] == "no fault" else faults.index(r["fault"]) - len(faults)
            v = [np.array([Z[k][b][w][:, i, li][..., pick].mean() for b in ids]) for w in ("model", "float")]
            if r["fault"] == "no fault":
                y = [sum(c * (W[:, su == p] @ x[su == p]) / W[:, su == p].sum(axis=1) for p, c in zip(parts, ck)) / ck.sum() for x in v]
                worst[k] = max(worst.get(k, 0.0), abs(y[0][0] - y[1][0]))
            else:
                y = [(W @ (tw * x)) / (W @ tw) for x in v]
            q = lambda x: [x[0], *np.quantile(x[1:], [0.025, 0.975])]  # noqa: E731
            mine += q(y[0]) + [y[1][0]] + q(y[0] - y[1]) + [max(abs((v[0] - v[1])[su == p].mean()) for p in parts)]
            old += [float(r[c]) for c in ("checker", "checker_lo", "checker_hi", "float", "difference", "difference_lo", "difference_hi", "largest_part")]
        cs += [[k, b, *Z[k][b]["codes"][j][:11]] for b in ids for j in range(len(Z[k][b]["codes"]))]
        for r in (r for r in table(run / "self_test.csv") if r["network"] == k):
            j = [float(r["silent"]), float(r["reported"])]
            c = [Z[k][b]["self_test"][:, :, P["shares"].index(j)] for b, p in zip(ids, su) if p == r["part"]]
            lost += [int(r["groups"]) - sum(x.size for x in c), int(r["passed"]) - sum(int(x.sum()) for x in c)]
    close("D windows.csv: shares, differences, intervals", mine, old)
    line("D self_test.csv", len(lost), sum(x != 0 for x in lost))
    rows = table(run / "codes.csv")
    line("D codes.csv", 13 * len(rows), sum(int(a[0] != r["network"]) + sum(float(x) != float(y) for x, y in zip(a[1:], list(r.values())[1:])) for a, r in zip(cs, rows)) + abs(len(cs) - len(rows)))
    line("D G2 as in the log", 1, int(f"both networks): {max(worst.values()) <= e['g2_rate']} (largest {worst['resnet']:.5f} and {worst['vit']:.5f})" not in log))
    reg, gone, n, bad = {(r["network"], r["part"], r["register"]): r for r in table(run / "registers.csv")}, [], 0, 0
    for k, N in nets.items():
        for part in N.parts:
            f = run / "registers" / f"{k}_{part}" / "registers.txt"
            if not f.exists():
                continue
            txt, tab = [x.split() for x in f.read_text().splitlines()], {}
            for x in txt[1:]:
                pairs = [(j // 8, p, q) for j, (p, q) in enumerate(zip(txt[0][5], x[5])) if p != q]
                miss, false = sorted({P["windows"][j] for j, p, _ in pairs if p == "1"}), sorted({P["windows"][j] for j, p, _ in pairs if p == "0"})
                seen = [x[4][::-1][j] != "1" for j in range(len(P["shares"]))]
                v = [x[3] == "0", 1, bool(miss), bool(false), bool(pairs)] + [y for z in seen for y in (z, bool(pairs) and not z, bool(miss) and not z)]
                for key in (NAMES[int(x[0])], "all"):
                    tab[key] = [p + int(q) for p, q in zip(tab.get(key, [0] * len(v)), v)]
                if pairs and not seen[-1]:
                    gone.append([k, part, NAMES[int(x[0])], x[1], x[2], x[3], " ".join(miss), " ".join(false)])
            for key, v in tab.items():
                w = [int(y) for y in list(reg[k, part, key].values())[3:]]
                n, bad = n + len(v), bad + sum(p != q for p, q in zip(v, w))
    line("D registers.csv", n, bad)
    w = [list(r.values()) for r in table(run / "missed.csv") if r["network"]]
    line("D missed.csv", len(w), sum(x != y for x, y in zip(gone, w)) + abs(len(w) - len(gone)))
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
