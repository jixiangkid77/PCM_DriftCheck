#!/usr/bin/env python3
"""Independent check of an E18.2 run, written from experiments/E18.2/E18_2_protocol.md and the plan; the experiment code is not used.
Device formulas, fault sites and weights of the replicates are those of the check of E17, the moments of the law those of the check of E17.2, window sums and
output those of the check of E18.

  A  plan against the protocol, hashed inputs of the run, input codes of both networks, shape of the records, group with the fault
  B  arrays rebuilt from the draws, in every arm of their network and at every age: converter step, width of t0, mean squares, means, codes, window sums of
     the healthy groups and of the group with a fault, change by every fault, width of the law. A short run is rebuilt whole, of a formal one every tile on
     --chips of its eight chips, not the same ones for every tile
  C  every table from the records, with intervals, claims and Holm. After t0 a window within rounding of its limit can fall to either side

    python experiments/E18.2/independent/e182_check.py --run results/E18.2/<runstamp> [--chips 4] [--plant]

--plant changes records and tables in memory, one at a time, and shows that the check finds each change."""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2", "E18")]
from e17_check import GMIN, M, Net as ResNet, adc, draws, drift_exponent, read_state, s_prog, set_bit, site, ss, table  # noqa: E402
from e18_check import FAULTS, GRID, LIMIT, LOG, NINE, at_edge, equal, moments, own, three  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
NETS, KINDS = ("resnet", "vit"), (("layer1", "layer2", "layer3", "layer4"), ("qkv", "proj", "fc1", "fc2"))
ARMS = {"resnet": (0, 0, 0, "as they are"), "resnet_signs": (0, 1, 0, "random signs"),               # network of the stored values, number of the arm in it,
        "resnet_row_signs": (0, 2, 0, "one sign per row"), "resnet_on_vit_magnitudes": (0, 3, 1, "magnitudes"),                  # network of the inputs, inputs
        "vit": (1, 0, 1, "as they are"), "vit_magnitudes": (1, 1, 1, "magnitudes"), "vit_positive": (1, 2, 1, "positive parts"),
        "vit_on_resnet_inputs": (1, 3, 0, "as they are")}
RULES = {"constant": (1, "constant"), "probe_t0": (0, "constant"), "law_zero": (1, "law"), "law": (0, "law")}                    # centre, width in use
CENTRES, PROBE, ZERO = ("probe", "zero"), 0, 1
RUNS = ("results/E17/20261224_2358", "results/E17.2/20261225_1413", "results/E18/20261228_0318")
SEED18 = 20261360                                                                                    # tiles of the transformer
FULL = {"seed_base": 20261390, "chips": 8, "n_boot": 1000}
ALWAYS = {"model": "hermes1", "t": [1.0, 1e2, 1e4, 1e6], "corr": 0.65, "law_draws": 16, "share": 0.005, "t_primary": 1e4, "level": 0.95}
ARRAY = {"e15": {"adc_bits_data": 8, "adc_bits_ck": 10, "fs_margin": 1.1, "probe_range": 0.9, "n_learn": 512, "n_test": 256, "eval_runs": [8, 1000], "window": 100},
         "e14": {"g_min": GMIN, "m": M, "tile": 128}}
ROWS, STORED, DESIGN, TEST, USED, WINDOWS = 128, 768, 512, 256, 8000, 80
LEVELS, PROBE_LEVELS = (255, 127), 127                                                               # full scale of the input codes; steps of the probe per sign, every arm
CLAIMS = {"P1": ("rise", "constant", "resnet", "resnet_signs"), "P2": ("rise", "constant", "vit_magnitudes", "vit"),
          "P3": ("rise", "constant", "resnet_on_vit_magnitudes", "vit_magnitudes"), "P4": ("rise", "probe_t0", "resnet", None),
          "P5": ("open", "law", "resnet", "resnet_signs"), "P6": ("open", "law", "vit_magnitudes", "vit"), "P7": ("open", "law", "vit_positive", "vit")}
EXACT, SINGLE = 1e-9, 1e-6                                                                           # what may differ: 64 and 32 bits
LAW = 2e-4                                                                                           # two integrations of the law, as in the check of E14.8; inputs of one sign add up its errors
MOVED = 0.1, 0.05                                                                                    # most that a code at an edge can change, relative and absolute


class Run:
    """Files of the run and its inputs; a value in `new` stands for the one in the file."""

    def __init__(self, path):
        self.path, self.new, self.kept, self.files, self.next = path, {}, {}, {}, 0                   # next: tiles by which the inputs are moved, to plant an error
        self.cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.plan, self.e = self.cfg["plan"], self.cfg["plan"]["e182"]
        self.T, self.seed, self.chips, self.smoke = self.e["t"], self.e["seed_base"], self.e["chips"], self.plan["smoke"]
        W, w = ResNet().V, np.load(REPO / "data" / "E18" / "weights_vit_hwa.npz")
        self.V, self.kind = ([], []), ([], [])
        for n, r, k, columns in json.loads((REPO / RUNS[0] / "partial" / "blocks.json").read_text(encoding="utf-8"))["blocks"]["use"]:
            self.V[0].append(W[n][r:r + ROWS, k:k + columns])
            self.kind[0].append(n.split(".")[0])
        names = [k[:-7] for k in w.files if k.endswith(".weight") and w[k].ndim > 1][1:-1]            # without patch embedding and classifier
        for m, n in enumerate(names):
            v = w[n + ".weight"].reshape(len(w[n + ".weight"]), -1).T
            at = [(i, j) for i in range(0, v.shape[0] - ROWS + 1, ROWS) for j in range(0, v.shape[1] - ROWS + 1, ROWS)]
            p = ss(SEED18, 1, m).permutation(len(at))
            for i in sorted(p[2:4] if len(at) > 1 else p):                                            # the two tiles of the evaluation
                self.V[1].append(np.clip(v[at[i][0]:at[i][0] + ROWS, at[i][1]:at[i][1] + ROWS].astype(float) / float(np.abs(v).max()), -1, 1))
                self.kind[1].append(n.split(".")[-1])
        self.tiles = [range(0, len(v), 9 if self.smoke else 1) for v in self.V]

    def table(self, name):
        return self.new.get(name) or self.kept.setdefault(name, table(self.path / f"{name}.csv"))

    def record(self, net, b):
        if (net, b) not in self.kept:
            with np.load(self.path / "records" / f"{NETS[net]}_{b}.npz") as z:
                self.kept[net, b] = {k: z[k] for k in z.files}
        return self.new.get((net, b), self.kept[net, b])

    def codes(self, net, b, c, i, part):
        """Input codes of a tile of a network on a chip (counted from 0) at the age i."""
        if (net, c) not in self.files:
            self.files[net, c] = np.load(REPO / self.source(net, c))
        return self.files[net, c][f"{part}_{i}_{b}"]

    @staticmethod
    def source(net, c):
        """File with the input codes of a chip."""
        return f"{RUNS[1 + net]}/partial/" + (f"use_{c}.npz" if net else f"chip_{8 + c}.npz")

    def inputs(self, arm, b, c, i, part, once=False):
        """Inputs of an arm over full scale; b: tile of the stored values. once: signs of the first inference in all, or of the next tile, to plant an error."""
        _, _, net, how = ARMS[arm]
        x = self.codes(net, (b + self.next) % len(self.V[net]), c, i, part) / float(LEVELS[net])
        if how == "random signs":
            s = 2 * ss(self.seed, 2, b, c, i, ("store", "use").index(part)).integers(0, 2, x.shape) - 1
            return x * (s[:1] if once else s)
        if how == "one sign per row":
            return x * (2 * ss(self.seed, 2, b + once, 99).integers(0, 2, ROWS) - 1)
        return np.abs(x) if how == "magnitudes" else np.maximum(x, 0) if how == "positive parts" else x


# ---- an array ----
def with_checksum(v):
    """Stored values of the data columns and of one checksum column per group of 16."""
    return np.concatenate([v, np.clip(v.reshape(ROWS, -1, M).sum(axis=2) / M, -1, 1)], axis=1)


def targets(V):
    return GMIN + (1 - GMIN) * np.maximum(V, 0), GMIN + (1 - GMIN) * np.maximum(-V, 0)


def design(R, arm, b):
    """Converter step and probe input of a tile in the inputs of an arm."""
    X, y = R.inputs(arm, b, 0, 0, "store")[:DESIGN], with_checksum(R.V[ARMS[arm][0]][b]) * (1 - GMIN)
    q, v = 1.1 * float(np.abs(X @ y).max()) / 128, X.mean(axis=0)
    v = v / np.abs(v).max()
    return q, np.rint(PROBE_LEVELS * v * min(1.0, 0.9 * 128 * q / float(np.abs(v @ y).max()))) / PROBE_LEVELS


class Array:
    """A tile of a chip with its checksum columns: devices, read noise and site of the faults, the same in every arm."""

    def __init__(self, R, net, b, c):
        self.R, self.key, V = R, (net, b, c), with_checksum(R.V[net][b])
        self.C = R.V[net][b].shape[1]
        self.K, self.at = self.C // M, site(R.seed, b, c, ROWS, self.C // M)
        self.tp, tn = targets(V)
        z = np.random.default_rng(np.random.SeedSequence([R.seed, 1, net, b, c]).spawn(3)[0]).standard_normal((4,) + V.shape)
        self.d = [(np.maximum(g + s_prog(g) * a, 0), drift_exponent(g, n)) for g, a, n in ((self.tp, z[0], z[2]), (tn, z[1], z[3]))]

    def pair(self, t, z, on=slice(None)):
        return [read_state(g[:, on], nu[:, on], t, e[:, on]) for (g, nu), e in zip(self.d, z)]

    def residual(self, y, q):
        """Residuals in sixteenths of a step, codes, and where a sum lies at an edge."""
        cd, ck = adc(y[:, :self.C], q, 8), adc(y[:, self.C:], q / 4, 10)
        return 4 * ck - cd.reshape(-1, self.K, M).sum(axis=2), cd, ck, at_edge(y[:, :self.C], q).reshape(-1, self.K, M).any(axis=2) | at_edge(y[:, self.C:], q / 4)

    def states(self, t, z):
        """Columns of the group with a fault that a fault changes, and their conductances."""
        at, out = self.at, {}
        cols = np.r_[at["g"] * M:(at["g"] + 1) * M, self.C + at["g"]]
        P, N = self.pair(t, z, cols)
        for f in FAULTS[:5]:
            p, n = P.copy(), N.copy()
            j = np.array([M]) if f.startswith("checksum") else np.array([at["j1"]])
            if f == "data_pair_open":
                p[:, j] = n[:, j] = 0
            elif f.endswith("open"):
                (n if at["pol"] else p)[:, j] = 0
            else:
                i, j = (at["i8"], at["j8"]) if f == "data_group8_stuck" else (np.array([at["i1"]]), j)
                x = self.tp[i, cols[j]]
                p[i, j] = np.where(x - GMIN < 1 - x, 1.0, GMIN)                                       # the end of the range that is further away
            out[f] = np.unique(j), (p - n)[:, np.unique(j)]
        return out

    def faulty(self, X, f, states, cd, ck, q):
        """Residual of the group with the fault f, and where a changed sum lies at an edge."""
        g, j1 = self.at["g"], self.at["j1"]
        cg, kg = cd[:, g * M:(g + 1) * M].copy(), ck[:, g]
        if f.startswith("adc"):
            cg[:, j1] = set_bit(cg[:, j1], int(f[4]), int(f[6]))
            return 4 * kg - cg.sum(axis=1), np.zeros(len(X), bool)
        on, G = states[f]
        y = X @ G
        if on[0] == M:
            return 4 * adc(y[:, 0], q / 4, 10) - cg.sum(axis=1), at_edge(y[:, 0], q / 4)
        cg[:, on] = adc(y, q, 8)
        return 4 * kg - cg.sum(axis=1), at_edge(y, q).any(axis=1)

    def rebuild(self, arms, corr=None, once=False, signs=True):
        """Every record of the array in the given arms. corr, once, signs: other definitions, to plant an error."""
        (net, b, c), R, g, out = self.key, self.R, self.at["g"], {a: {} for a in arms}
        corr, plans = R.e["corr"] if corr is None else corr, {a: design(R, a, b) for a in arms}
        for i, t in enumerate(R.T):
            rng, before = ss(R.seed, 3, net, b, c, i), max(t / 2, 1.0)
            z = [rng.standard_normal((2,) + self.tp.shape) for _ in range(3)]                         # probe, own part of the test inferences, in use
            S = [np.subtract(*self.pair(a, e)) for a, e in ((before, z[0]), (before, corr * z[0] + math.sqrt(1 - corr ** 2) * z[1]), (t, z[2]))]
            states = self.states(t, z[2])
            for arm in arms:
                (q, p), o = plans[arm], out[arm]
                u = np.array([(np.sign(p) if signs else np.ones(ROWS)) / np.abs(p).sum(), np.zeros(ROWS)]).T          # factors of the centres are x.u
                put = lambda k, v: o.setdefault(k, []).append(v)  # noqa: E731
                P, *_, e1 = self.residual(p[None] @ S[0], q)
                x = R.inputs(arm, b, c, i, "store", once)[-TEST:]
                n, *_, e2 = self.residual(x @ S[1], q)
                if i == 0:
                    o["step"], o["s0"] = q, own(np.array([((n - a[:, None] * P) ** 2).mean(axis=0) for a in (x @ u).T])) * q / 16
                    first = bool(e1.any() or e2.any())
                    o["e_s0"] = np.array(first)
                w, X = o["s0"] * 16 / q, R.inputs(arm, b, c, i, "use", once)
                n, cd, ck, e = self.residual(X @ S[2], q)
                A, soft = (X @ u).T, bool(e1.any()) or bool(o["e_s0"])
                r = np.array([n - a[:, None] * P for a in A])
                put("healthy", [three(y / v) for y, v in zip(r, w)])
                put("e_healthy", e.reshape(-1, 100, self.K).any(axis=1) | soft)
                put("square", (r ** 2).mean(axis=(1, 2)) / 256)
                put("mean", (r.mean(axis=1) ** 2).mean(axis=1) / 256)
                put("codes", np.mean(cd ** 2))
                put("e_codes", bool(e.any()) or soft)
                y, e = [np.stack(v, axis=1) for v in zip(*[self.faulty(X, f, states, cd, ck, q) for f in FAULTS])]
                put("faulty", [three((y - a[:, None] * P[0, g]) / v[g]) for a, v in zip(A, w)])
                put("e_faulty", e.reshape(-1, 100, len(FAULTS)).any(axis=1) | o["e_healthy"][-1][:, g, None])
                y = y - n[:, g, None]                                                                 # change by the faults
                put("shift", np.stack([np.sqrt((y ** 2).mean(axis=0)), np.abs(y.mean(axis=0))], axis=-1) / w[PROBE][g])            # over the width of t0
                put("e_shift", bool(o["e_faulty"][-1].any()) or soft)
        return {a: {k: np.array(v) for k, v in o.items()} for a, o in out.items()}


def law(R, arm, b, chips):
    """Width of the law over that of t0: centre x age x chip."""
    (net, number, *_), V = ARMS[arm], with_checksum(R.V[ARMS[arm][0]][b])
    (q, p), C, targ = design(R, arm, b), R.V[net][b].shape[1], targets(V)
    group = lambda y: y[..., C:] - y[..., :C].reshape(*y.shape[:-1], -1, M).mean(axis=-1)  # noqa: E731
    move, out = np.zeros((len(R.T), R.e["law_draws"])), np.empty((2, len(R.T), len(chips)))
    for j in range(R.e["law_draws"]):
        r1, r2 = [np.random.default_rng(x) for x in np.random.SeedSequence([R.seed, 5, net, number, b, j]).spawn(2)]
        z = r1.standard_normal((4,) + V.shape)
        d = [(np.maximum(g + s_prog(g) * z[k], 0), drift_exponent(g, z[2 + k])) for k, g in enumerate(targ)]

        def probed(t):
            e = r2.standard_normal((2,) + V.shape)
            return group(p @ (read_state(*d[0], t, e[0]) - read_state(*d[1], t, e[1])))
        for i, t in enumerate(R.T):
            move[i, j] = np.mean((probed(t) - probed(max(t / 2, 1.0))) ** 2)                          # drift of the probe since the renewal
    for i, t in enumerate(R.T):
        m, x = [np.interp(V, GRID, y) for y in moments(t)]
        mu, va = group(m), x[:, C:] + x[:, :C].reshape(ROWS, -1, M).sum(axis=2) / M ** 2
        for k, c in enumerate(chips):
            X = R.inputs(arm, b, c, i, "store")
            for o, a in enumerate((X @ np.sign(p) / np.abs(p).sum(), np.zeros(STORED))):
                Z, a2 = X - np.outer(a, p), np.mean(a * a)
                G = Z.T @ Z / STORED
                out[o, i, k] = np.mean(((G @ mu) * mu).sum(axis=0) + np.diag(G) @ va) + a2 * move[i].mean() + (1 + a2) * q ** 2 / 96
    return np.sqrt(out / out[:, :1])


# ---- parts of the check ----
def check_plan(R):
    known = {k: v for k, v in R.cfg["input_sha256"].items() if not R.smoke or k.startswith(("data", "results", "src"))}
    LOG.line("A hashed inputs of config.json equal the files or a version of them in the history", len(known), sum(not same_version(REPO, k, v) for k, v in known.items()))
    files = [f"{RUNS[0]}/partial/blocks.json"] + [R.source(n, c) for n in (0, 1) for c in range(R.chips)]
    LOG.line("A hashes of the tiles of the ResNet-18 and of every file with input codes are there", len(files), sum(not known.get(k) for k in files))
    x = [[list(a) for a in R.plan["arms"]] == [[k, NETS[n], NETS[o], how] for k, (n, _, o, how) in ARMS.items()], list(R.plan["runs"]) == list(RUNS), R.plan["faults"] == FAULTS,
         [list(r) for r in R.plan["rules"]] == [[k, CENTRES[o], w] for k, (o, w) in RULES.items()], R.cfg["config"] == R.e]
    want = ALWAYS | ({} if R.smoke else FULL)
    LOG.line("A plan: seed, ages, chips, correlation, share, law, replicates; arms, rules, faults, source runs; array of E15", len(want) + len(x) + sum(map(len, ARRAY.values())),
             sum(R.e[k] != v for k, v in want.items()) + x.count(False) + sum(R.plan[k][j] != w for k, v in ARRAY.items() for j, w in v.items()))
    bad = n = 0
    for net in (0, 1):
        for c in range(R.chips):
            for b in R.tiles[net]:
                for i, part in np.ndindex(len(R.T), 2):
                    x, n = R.codes(net, b, c, i, ("store", "use")[part]), n + 1
                    bad += x.shape != ((STORED, USED)[part], ROWS) or x.dtype != (np.int8 if net else np.uint8) or (net == 1 and x.min() < -127)
    LOG.line("A input codes of every tile, chip and age: 768 stored and 8000 in use, range of the codes", n, bad)
    bad = 0
    for net in (0, 1):
        arms = sum(a[0] == net for a in ARMS.values())
        for b in R.tiles[net]:
            z, K = R.record(net, b), R.V[net][b].shape[1] // M
            shape = (arms, 2, len(R.T), R.chips)
            want = {"healthy": (*shape, WINDOWS, K, 2), "faulty": (*shape, WINDOWS, len(FAULTS), 2), "rho": shape, "s0": (arms, 2, R.chips, K), "square": shape, "mean": shape,
                    "codes": (arms, *shape[2:]), "shift": (arms, *shape[2:], len(FAULTS), 2), "group": (R.chips,), "step": (arms,)}
            bad += len(set(want) ^ set(z)) + sum(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in want.items())
            bad += [int(g) for g in z["group"]] != [site(R.seed, b, c, ROWS, K)["g"] for c in range(R.chips)]
    there = {x.name for x in (R.path / "records").iterdir()} ^ {f"{NETS[n]}_{b}.npz" for n in (0, 1) for b in R.tiles[n]}
    LOG.line("A records: one of every tile, shapes, finite values, group with the fault", sum(map(len, R.tiles)), int(bad) + len(there))


NAMES = {"step": ("converter step", EXACT), "s0": ("width of t0, both centres", EXACT), "square": ("mean square of the residual, both centres", EXACT),
         "mean": ("squared mean per group, both centres", EXACT), "codes": ("mean square of the data codes", EXACT), "healthy": ("healthy windows, both centres", SINGLE),
         "faulty": ("group with a fault, every fault, both centres", SINGLE), "shift": ("change by every fault over the width of the law", EXACT)}


def check_arrays(R, which, with_law=True):
    """which: network, tile, chip. The widths in `shift` are those of the run, which are checked by themselves."""
    seen, laws, largest = {}, {}, 0.0
    for net, b, c in which:
        arms = [a for a in ARMS if ARMS[a][0] == net]
        z = R.record(net, b)
        for arm, m in Array(R, net, b, c).rebuild(arms).items():
            k = ARMS[arm][1]
            rec = {"step": z["step"][k], "s0": z["s0"][k][:, c], "square": z["square"][k][:, :, c].T, "mean": z["mean"][k][:, :, c].T, "codes": z["codes"][k][:, c],
                   "healthy": np.moveaxis(z["healthy"][k][:, :, c], 0, 1), "faulty": np.moveaxis(z["faulty"][k][:, :, c], 0, 1), "shift": z["shift"][k][:, c]}
            m["shift"] = m["shift"] / z["rho"][k][PROBE, :, c][:, None, None]
            wide = (slice(None), None)
            soft = {"step": False, "s0": m["e_s0"], "square": m["e_codes"][wide], "mean": m["e_codes"][wide], "codes": m["e_codes"], "healthy": m["e_healthy"][:, None, ..., None],
                    "faulty": m["e_faulty"][:, None, ..., None], "shift": m["e_shift"][:, None, None]}
            for key, (_, tol) in NAMES.items():
                d, size = np.abs(m[key] - rec[key]), np.abs(m[key])
                off = ~(d <= tol * size + tol * 1e-3)
                s, n = int((off & soft[key] & (d <= MOVED[0] * size + MOVED[1])).sum()), seen.setdefault((arm, key), [0, 0, 0])
                n[0], n[1], n[2] = n[0] + off.size, n[1] + int(off.sum()) - s, n[2] + s
            laws.setdefault((arm, b), []).append(c)
    for arm in ARMS:
        some = [w for w in which if w[0] == ARMS[arm][0]]
        for key, (name, _) in NAMES.items() if some else ():
            n = seen[arm, key]
            LOG.line(f"B {arm}, {len({w[1] for w in some})} tiles, {len(some)} arrays: {name}", *n[:2], f"[{n[2]} from a sum at an edge]" if n[2] else "")
        if some and with_law:
            a, r = zip(*[(law(R, arm, b, cs), R.record(ARMS[arm][0], b)["rho"][ARMS[arm][1]][..., cs]) for (x, b), cs in laws.items() if x == arm])
            a, r = np.concatenate(a, axis=-1), np.concatenate(r, axis=-1)
            equal(f"B {arm}: width of the law over that of t0, both centres", a, r, LAW)
            largest = max(largest, float(np.abs(a / r - 1).max()))
    if with_law:
        LOG.say(f"  largest departure of a width of the law {largest:.1e}, allowed {LAW:.0e}")


# ---- tables ----
class Tables:
    """Every table from the records; near: all limits raised by this share."""

    def __init__(self, R, near=0.0):
        self.R, self.near, self.want, self.B = R, near, {k: {} for k in ("parts", "rates", "detection", "shifts", "primary", "p")}, R.e["n_boot"]
        self.W = [draws([R.kind[n][b] for b in R.tiles[n]], self.B, R.seed, 11, n) for n in (0, 1)]
        self.rate, self.found = {}, {}
        for arm, (net, k, *_) in ARMS.items():
            Z = [{key: R.record(net, b)[key] if key == "group" else R.record(net, b)[key][k] for key in ("healthy", "faulty", "rho", "s0", "square", "mean", "codes", "shift", "step", "group")}
                 for b in R.tiles[net]]
            self.parts(arm, net, Z)
            self.windows(arm, net, Z)
        self.claims()

    def ends(self, v):
        return [float(v[0]), *np.quantile(v[1:], [(1 - self.R.e["level"]) / 2, (1 + self.R.e["level"]) / 2])]

    def mean(self, net, h):
        """Replicates of a mean over the tiles, each counted once."""
        return (self.W[net] * h).sum(axis=-1) / self.W[net].sum(axis=-1)

    def parts(self, arm, net, Z):
        sq, me = [np.array([z[k] for z in Z]) for k in ("square", "mean")]                            # tile x centre x age x chip
        cd, rms = np.array([z["codes"] for z in Z]), lambda x: float(np.sqrt(x.mean()))
        wide = np.array([z["s0"][PROBE].mean(axis=-1) * z["rho"][PROBE] / z["step"] for z in Z])      # tile x age x chip
        for i, t in enumerate(self.R.T):
            share = self.ends(self.mean(net, (me[:, ZERO, i] / sq[:, ZERO, i]).mean(axis=1)))
            self.want["parts"][arm, t] = [rms(sq[:, ZERO, i]), rms(sq[:, ZERO, i]) / rms(sq[:, ZERO, 0]), *share, sq[:, PROBE, i].mean() / sq[:, ZERO, i].mean(), rms(me[:, ZERO, i]),
                                          rms(cd[:, i]), wide[:, i].mean()]
            for f, x in zip(FAULTS, np.moveaxis(np.array([z["shift"][i] for z in Z]), 2, 0)):         # tile x chip x 2
                self.want["shifts"][arm, t, f] = [np.median(x[..., 0]), np.median(x[..., 1])]

    def limits(self, net, Z, o):
        """Per tile and replicate the two limits of its stage or kind: smallest value with at least 1 - share of the healthy windows of t0 up to it."""
        out, kind = np.empty((self.B + 1, len(Z), 2)), np.array([self.R.kind[net][b] for b in self.R.tiles[net]])
        for k in dict.fromkeys(kind):
            on = np.nonzero(kind == k)[0]
            for j in (0, 1):
                v = [Z[b]["healthy"][o, 0, ..., j].astype(float).ravel() for b in on]
                of, v = np.repeat(on, [x.size for x in v]), np.concatenate(v)
                i = np.argsort(v, kind="stable")[::-1]
                total, m = (self.W[net][:, on] * [(of == b).sum() for b in on]).sum(axis=1), len(v) // 20
                while True:                                                                           # the largest values are enough, unless a replicate leaves most of them out
                    n = (self.W[net][:, of[i[:m]]].cumsum(axis=1) <= self.R.e["share"] * total[:, None] + 1e-9).sum(axis=1)
                    if n.max() < min(m, len(v)):
                        break
                    m *= 2
                out[:, on, j] = v[i[n]][:, None]
        return out * (1 + self.near)

    @staticmethod
    def above(x, L):
        """Share of the windows above one of the two limits of every replicate."""
        a, b = x[..., 0].ravel(), x[..., 1].ravel()
        lo, hi = L.min(axis=0), L.max(axis=0)
        sure = (a > hi[0]) | (b > hi[1])
        some = ~sure & ((a > lo[0]) | (b > lo[1]))
        return (sure.sum() + ((a[some] > L[:, :1]) | (b[some] > L[:, 1:])).sum(axis=1)) / a.size

    def windows(self, arm, net, Z):
        L = [self.limits(net, Z, o) for o in (PROBE, ZERO)]
        for rule, (o, w) in RULES.items():
            for i, t in enumerate(self.R.T):
                h, f = np.empty((self.B + 1, len(Z))), np.empty((len(FAULTS), self.B + 1, len(Z)))
                for b, z in enumerate(Z):
                    r = z["rho"][o, i] if w == "law" else np.ones(self.R.chips)
                    r = np.stack([r, r ** 2], axis=-1)[:, None, None]
                    h[:, b] = self.above(z["healthy"][o, i] / r, L[o][:, b])
                    y = z["faulty"][o, i] / r
                    for a in range(len(FAULTS)):
                        f[a, :, b] = self.above(y[:, :, a], L[o][:, b])
                self.rate[arm, rule, t] = self.mean(net, h)
                self.want["rates"][arm, rule, t] = self.ends(self.rate[arm, rule, t])
                v = {a: self.mean(net, x) for a, x in zip(FAULTS, f)}
                v["nine"] = np.mean([v[FAULTS[a]] for a in NINE], axis=0)
                self.found[arm, rule, t] = v["data_line_open"]
                self.want["detection"].update({(arm, rule, t, a): self.ends(x) for a, x in v.items()})

    def claims(self):
        T, t, est = self.R.T, self.R.e["t_primary"], {}
        for k, (what, rule, a, b) in CLAIMS.items():
            v = [self.rate[x, rule, T[-1]] - self.rate[x, rule, T[0]] if what == "rise" else self.found[x, rule, t] for x in (a, b) if x]
            est[k] = v[0] - v[1] if b else v[0]
        p = {k: max(2 / self.B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k, v in est.items()}
        h = 0.0
        for n, k in enumerate(sorted(p, key=lambda k: p[k])):
            h = max(h, min(1.0, p[k] * (len(p) - n)))
            self.want["p"][k] = [p[k], h]
        self.want["primary"] = {k: self.ends(v) for k, v in est.items()}


COLUMNS = {                                                                                          # table: file, key, columns, what it says
    "parts": ("parts", lambda r: (r["arm"], float(r["t_rel"])),
              ("residual_steps", "over_t0", "share_of_the_mean", "lo", "hi", "left_with_the_probe", "mean_steps", "code_steps", "width_of_the_law_steps"), "parts of the residual"),
    "shifts": ("shifts", lambda r: (r["arm"], float(r["t_rel"]), r["fault"]), ("change_in_widths_median", "mean_change_in_widths_median"), "change by a fault"),
    "rates": ("rates", lambda r: (r["arm"], r["rule"], float(r["t_rel"])), ("windows_reported", "lo", "hi"), "healthy windows reported with their intervals"),
    "detection": ("detection", lambda r: (r["arm"], r["rule"], float(r["t_rel"]), r["fault"]), ("found", "lo", "hi"), "faults reported with their intervals"),
    "primary": ("primary", lambda r: r["id"], ("estimate", "lo", "hi"), "claims with their intervals"),
    "p": ("primary", lambda r: r["id"], ("p_at_most", "p_holm"), "p values, Holm")}


def check_tables(R, mine):
    """mine: a list that starts with the tables of this check; those with every limit raised and lowered are added when a value differs. At t0 the width in use
    is that of t0 and a limit is one of the values themselves, so nothing may differ there."""
    for name, (file, key, cols, what) in COLUMNS.items():
        rows, want = R.table(file), mine[0].want[name]
        k = [key(r) for r in rows]
        lost, both = len(set(k) ^ set(want)) + len(k) - len(set(k)), [(i, r) for i, r in zip(k, rows) if i in want]
        a, b = np.array([want[i] for i, _ in both], float), np.array([[float(r[c]) for c in cols] for _, r in both])
        off, soft = ~(np.abs(a - b) <= EXACT * np.maximum(1.0, np.abs(a))), 0
        if off.any() and name in ("rates", "detection", "primary"):
            if len(mine) == 1:
                mine += [Tables(R, x) for x in (LIMIT, -LIMIT)]
            y, later = np.array([[t.want[name][i] for i, _ in both] for t in mine], float), np.array([name == "primary" or i[2] > R.T[0] for i, _ in both])
            soft = int((off & later[:, None] & (np.abs(y - b) <= EXACT).any(axis=0)).sum())
        LOG.line(f"C {file}.csv: {what}", off.size, int(off.sum()) - soft + lost, f"[{soft} from a window at its limit]" if soft else "")


# ---- planted errors ----
def plant(R, tables):
    """Changes in memory, one at a time, and the items that find them."""
    c, last, arrays, tab = R.chips - 1, len(R.T) - 1, {}, [lambda: check_tables(R, tables)]
    for net in (0, 1):
        arrays[net] = R.tiles[net][len(R.tiles[net]) // 2]

    def rows(name, change):
        x = copy.deepcopy(R.table(name))
        change(x)
        return {name: x}

    def record(net, **new):
        """New values of the arrays of a tile; the values of a rebuilt array take the place of those of the chip."""
        z = R.record(net, arrays[net])
        return {(net, arrays[net]): z | new}

    def rebuilt(arm, keys, **how):
        (net, k, *_), R.next = ARMS[arm], how.pop("next", 0)
        m, z, new = Array(R, net, arrays[net], c).rebuild([arm], **how)[arm], R.record(net, arrays[net]), {}
        R.next = 0
        for key in keys:
            new[key] = z[key].copy()
            if key == "s0":
                new[key][k][:, c] = m[key]
            else:
                new[key][k][:, :, c] = np.moveaxis(m[key], 0, 1)
        return record(net, **new)

    def swapped(key, axis, a, b, net=0):
        x = R.record(net, arrays[net])[key]
        i = np.arange(x.shape[axis])
        i[[a, b]] = i[[b, a]]
        return record(net, **{key: np.take(x, i, axis=axis)})

    def one(net):
        return [lambda: check_arrays(R, [(net, arrays[net], c)])]
    vit = R.record(1, arrays[1])

    def exchange(x, *rules):
        a, b = [[r for r in x if r["arm"] == "resnet" and r["rule"] == k] for k in rules]
        for r, s in zip(a, b):
            for k in ("windows_reported", "lo", "hi"):
                r[k], s[k] = s[k], r[k]

    def fixed_limits(x):
        """Interval of one rate with the limits of the sample kept in the replicates."""
        r = next(r for r in x if (r["arm"], r["rule"], float(r["t_rel"])) == ("vit", "constant", R.T[-1]))
        t = tables[0]
        Z = [{k: R.record(1, b)[k][0] for k in ("healthy",)} for b in R.tiles[1]]
        L = t.limits(1, Z, ZERO)[:1]
        r["lo"], r["hi"] = map(str, t.ends(t.mean(1, np.array([t.above(z["healthy"][ZERO, last].astype(float), L[:, b])[0] for b, z in enumerate(Z)])))[1:])

    def thirteen(x):
        r = next(r for r in x if r["fault"] == "nine")
        r["found"] = str(np.mean([float(q["found"]) for q in x if q["fault"] in FAULTS and all(q[k] == r[k] for k in ("arm", "rule", "t_rel"))]))

    def ratio(x):
        r = x[-1]
        r["share_of_the_mean"] = str((float(r["mean_steps"]) / float(r["residual_steps"])) ** 2)

    def average(x):
        x[-1]["change_in_widths_median"] = str(np.mean([R.record(1, b)["shift"][-1, last, :, -1, 0] for b in R.tiles[1]]))

    def holm(x):
        for r in x:
            r["p_holm"] = r["p_at_most"]

    def alone(x):
        r, t = next(r for r in x if r["id"] == "P3"), tables[0].rate
        r["estimate"], r["lo"], r["hi"] = map(str, tables[0].ends(t["resnet_on_vit_magnitudes", "constant", R.T[-1]] - t["resnet_on_vit_magnitudes", "constant", R.T[0]]))

    def turned(x):
        r = next(r for r in x if r["id"] == "P6")
        r["estimate"], r["lo"], r["hi"] = (str(-float(r[k])) for k in ("estimate", "hi", "lo"))
    stats = ("healthy", "faulty")
    for what, new, part in (
            ("random signs once per row instead of per row and inference", lambda: rebuilt("resnet_signs", ("s0", "square", "mean", *stats), once=True), one(0)),
            ("signs of the rows of the next tile", lambda: rebuilt("resnet_row_signs", ("square", "mean", *stats), once=True), one(0)),
            ("inputs of the other network from the next tile", lambda: rebuilt("vit_on_resnet_inputs", ("square", "mean", *stats), next=1), one(1)),
            ("factor of the probe without its signs", lambda: rebuilt("vit", ("s0", *stats), signs=False), one(1)),
            ("read noise of the test inferences independent of the probe's", lambda: rebuilt("resnet", ("s0",), corr=0.0), one(0)),
            ("converter step of the inputs as they are for the arm with random signs", lambda: swapped("step", 0, 0, 1), one(0)),
            ("converter bit 6 stuck at 0 and at 1 exchanged", lambda: swapped("faulty", 5, 7, 8), one(0)),
            ("arms with magnitudes and with positive parts exchanged in the change by a fault", lambda: swapped("shift", 0, 1, 2, 1), one(1)),
            ("change by a fault over the width of t0", lambda: record(1, shift=vit["shift"] * vit["rho"][:, PROBE][..., None, None]), one(1)),
            ("width of the law at the last two ages exchanged", lambda: swapped("rho", 2, last - 1, last), one(0)),
            ("squared means in steps of the checksum converter", lambda: record(1, mean=vit["mean"] * 16), one(1)),
            ("rates.csv: rules `constant` and `law_zero` exchanged in one arm", lambda: rows("rates", lambda x: exchange(x, "constant", "law_zero")), tab),
            ("rates.csv: rules `probe_t0` and `constant` exchanged in one arm", lambda: rows("rates", lambda x: exchange(x, "probe_t0", "constant")), tab),
            ("rates.csv: one interval with the limits of the sample", lambda: rows("rates", fixed_limits), tab),
            ("detection.csv: one mean over the thirteen faults", lambda: rows("detection", thirteen), tab),
            ("parts.csv: one share as a ratio of the means", lambda: rows("parts", ratio), tab),
            ("shifts.csv: one mean instead of the median", lambda: rows("shifts", average), tab),
            ("primary.csv: P3 without the arm that it is compared with", lambda: rows("primary", alone), tab),
            ("primary.csv: P6 with the arms exchanged", lambda: rows("primary", turned), tab),
            ("primary.csv: p values without correction", lambda: rows("primary", holm), tab)):
        new = new()
        LOG.quiet, LOG.bad, R.new = True, [], new
        for f in part:
            f()
        by, R.new, LOG.quiet = LOG.bad, {}, False
        LOG.say(f"planted: {what:<84s} {'found by: ' + '; '.join(by) if by else 'NOT FOUND'}")
        yield bool(by)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--chips", type=int, default=4, help="chips per tile that are rebuilt on a formal run")
    ap.add_argument("--plant", action="store_true", help="plant errors instead of writing the result")
    a, t0 = ap.parse_args(), time.time()
    R = Run(Path(a.run).resolve())
    if not a.plant:
        LOG.file = open(R.path / "independent_check.txt", "w", encoding="utf-8")
    check_plan(R)
    LOG.say(f"  {time.time() - t0:.0f} s")
    if not a.plant:
        check_arrays(R, [(net, b, (b + k) % R.chips) for net in (0, 1) for b in R.tiles[net] for k in range(R.chips if R.smoke else min(a.chips, R.chips))])
        LOG.say(f"  {time.time() - t0:.0f} s")
    tables = [Tables(R)]
    check_tables(R, tables)
    bad, end = list(LOG.bad), ""
    if a.plant:
        seen = list(plant(R, tables))
        end, bad = f"; {sum(seen)} of {len(seen)} planted errors found", bad + ["planted"] * (not all(seen))
    LOG.say(f"R3 independent check: {'FAIL' if bad else 'PASS'}{end} ({time.time() - t0:.0f} s)")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
