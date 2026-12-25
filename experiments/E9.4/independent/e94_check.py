#!/usr/bin/env python3
"""Independent check of an E9.4 run, written from experiments/E9.4/E9_4_protocol.md and the plan; the experiment code is not
used. The device formulas are those of the check of E17.

    python experiments/E9.4/independent/e94_check.py --run results/E9.4/<runstamp>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import close, line, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

REBUILD = 25


def mean_exponent(g):
    """Mean drift exponent at one target."""
    return min(max(-0.0387 * math.log(g) - 0.0182, 0.0720), 0.13) if g < 0.0945 else -0.0436 * g * g - 0.0126 * g + 0.0736


def rebuild(a, e, T):
    w_, d_, r_, x_ = [np.random.default_rng(s) for s in np.random.SeedSequence([e["seed_base"], a]).spawn(4)]
    R, C, m, lo = e["R"], e["C"], e["m"], e["g_min"]
    K, span = C // m, 1 - lo
    w = np.clip(e["sigma_w"] * w_.standard_normal((R, C)), -1, 1)
    groups = [np.arange(k * m, k * m + m) for k in range(K)]
    v = np.column_stack([w] + [np.clip(c / m * w[:, g].sum(axis=1), -1, 1) for c in e["c_grid"] for g in groups])
    x = x_.random((e["n_inputs"], R))

    def make(target):
        gp = np.maximum(target + c17.s_prog(target) * d_.standard_normal(target.shape), 0)
        return gp, c17.drift_exponent(target, d_.standard_normal(target.shape))
    cells = [make(np.column_stack([lo + span * (1 + v) / 2, np.full(R, lo + span / 2)])), make(lo + span * np.maximum(v, 0)), make(lo + span * np.maximum(-v, 0)), make(lo + span * np.abs(v))]
    for up, down, mid in e["sign_levels"]:
        cells += [make(np.where(v >= 0, up, down)), make(np.array([mid]))]
    S1, S2, F, H = np.zeros((3, 3, len(T))), np.zeros((3, 3, len(T))), np.zeros((4, len(T)), int), np.zeros((4, len(T)), int)
    for i, t in enumerate(T):
        G = [c17.read_state(gp, nu, t, r_.standard_normal(gp.shape)) for gp, nu in cells]
        wrong = []
        for (up, down, _), s, ref in ((e["sign_levels"][0], G[4], G[5]), (e["sign_levels"][1], G[6], G[7])):
            for th in (ref[0], math.sqrt(up * down) * t ** -mean_exponent(up)):
                wrong.append((s > th) != (v >= 0))
        for k, bad in enumerate(wrong):
            F[k, i] = bad[:, :C + K].sum()
            H[k, i] = sum(bad[:, np.append(g, C + n)].any() for n, g in enumerate(groups))
        val = (2 * (G[0][:, :-1] - G[0][:, [-1]]) / span, (G[1] - G[2]) / span, (G[3] - lo) / span * np.sign(v + (v == 0)) * np.where(wrong[3], -1, 1))
        for k, u in enumerate(val):
            for ci, c in enumerate(e["c_grid"]):
                res = np.column_stack([x @ (u[:, C + ci * K + n] - c / m * u[:, g].sum(axis=1)) for n, g in enumerate(groups)])
                S1[k, ci, i], S2[k, ci, i] = res.sum(), np.square(res).sum()
    return S1, S2, F, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run, t0 = Path(ap.parse_args().run).resolve(), time.time()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    e, smoke = cfg["plan"]["e9_4"], cfg["plan"]["smoke"]
    if not smoke:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    T, Z, n = 10 ** (np.arange(e["half_decades"] + 1) / 2), np.load(run / "records" / "arrays.npz"), e["n_arrays"]
    pick = np.unique(np.linspace(0, n - 1, REBUILD).astype(int))
    mine = [rebuild(int(a), e, T) for a in pick]
    scale = np.sqrt(Z["square"][pick] * e["n_inputs"] * 8)
    line("C sums of the residual, rebuilt arrays", scale.size, int((np.abs(np.stack([x[0] for x in mine]) - Z["total"][pick]) > 1e-9 * scale).sum()))
    close("C sums of its square", np.stack([x[1] for x in mine]), Z["square"][pick], 1e-9)
    line("C flipped sign devices", len(pick) * 4 * len(T), int((np.stack([x[2] for x in mine]) != Z["flips"][pick]).sum()))
    line("C groups that hold one", len(pick) * 4 * len(T), int((np.stack([x[3] for x in mine]) != Z["held"][pick]).sum()))
    draw = np.random.default_rng(np.random.SeedSequence([e["seed_base"], 0, 1])).integers(0, n, (e["n_boot"], n))
    W = np.zeros((e["n_boot"] + 1, n))                                                  # how often each array is drawn; first row: once each
    W[0] = 1
    for i, d in enumerate(draw):
        np.add.at(W[i + 1], d, 1)

    def avg(x):
        return W @ x / n

    def ends(v):
        u = np.sort(v[1:])
        return [v[0], u[math.ceil(0.025 * len(u)) - 1], u[math.ceil(0.975 * len(u)) - 1]]
    N = e["n_inputs"] * e["C"] // e["m"]
    total, square, flips, held = (Z[x].astype(float) for x in ("total", "square", "flips", "held"))
    a, b = [], []
    for row in table(run / "residual.csv"):
        k, c, i = ("bias", "pair", "sign_magnitude").index(row["encoding"]), e["c_grid"].index(int(row["c"])), int(np.argmin(np.abs(T / float(row["t_rel"]) - 1)))
        mu = avg(total[:, k, c, i]) / N
        sd = np.sqrt(avg(square[:, k, c, i]) / N - mu * mu)
        for name, v in (("mean", mu), ("spread", sd), ("mean_over_spread", mu / sd)):
            a, b = a + ends(v), b + [float(row[name + x]) for x in ("", "_lo", "_hi")]
    a, b = np.array(a), np.array(b)
    line("D residual.csv with its intervals", a.size, int((np.abs(a - b) > 1e-8).sum()))
    a, b, rules = [], [], [(q[0], "{} {}".format(*e["sign_levels"][q[1]])) for q in cfg["plan"]["sign_rules"]]
    for row in table(run / "sign.csv"):
        k, i = rules.index((row["rule"], row["levels"])), int(np.argmin(np.abs(T / float(row["t_rel"]) - 1)))
        a += ends(avg(flips[:, k, i]) / (e["R"] * (e["C"] + 8))) + ends(avg(held[:, k, i]) / 8)
        b += [float(row[x]) for x in ("devices_flipped", "devices_lo", "devices_hi", "groups_with_one", "groups_lo", "groups_hi")]
    a, b = np.array(a), np.array(b)
    line("D sign.csv with its intervals", a.size, int((np.abs(a - b) > 1e-10).sum()))
    a, b = [], []
    for row in table(run / "edge.csv"):
        k, lv = rules.index((row["rule"], row["levels"])), float(row["groups_with_one"])

        def cross(y):
            top = 0.0
            for i, u in enumerate(y):
                if u >= lv:  # noqa: B023
                    return 1.0 if i == 0 else 10 ** ((i - 1) / 2 + (lv - top) / (u - top) / 2)  # noqa: B023
                top = max(top, u)
            return 1e99
        a, b = a + ends(np.array([cross(y) for y in avg(held[:, k]) / 8])), b + [min(float(row[x]), 1e99) for x in ("t_rel", "lo", "hi")]
    a, b = np.array(a), np.array(b)
    line("D edge.csv with its intervals", a.size, int((np.abs(a / b - 1) > 1e-6).sum()))
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
