#!/usr/bin/env python3
"""Independent check of an E18.3 run, written from experiments/E18.3/E18_3_protocol.md and the plan; the experiment code is not used.
Device formulas, fault sites and weights of the replicates are those of the check of E17, the moments of the law those of the check of E17.2, window sums
those of the check of E18.

  A  plan against the protocol, hashed inputs, shape of the records, group with the fault, converter steps against those of E18.2
  B  arrays rebuilt from the draws, in one step and in two, at every age: converter steps, windows of the healthy groups and of the group with a fault, of the four
     residuals around both centres; width of the law; development arrays at t0. A short run is rebuilt whole, of a formal one every tile on --chips of its chips and
     every development tile on one, not the same for every tile
  C  every table from the records, with intervals, claims and Holm. After t0 a window within rounding of its limit can fall to either side

    python experiments/E18.3/independent/e183_check.py results/E18.3/<runstamp> [--chips 3]"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2", "E18")]
from e17_check import GMIN, M, adc, draws, drift_exponent, read_state, s_prog, set_bit, site, ss, table  # noqa: E402
from e18_check import FAULTS, GRID, NINE, at_edge, moments, own, three  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
E17, E18, E182 = "results/E17/20261224_2358", "results/E18/20261228_0318", "results/E18.2/20261228_0516"
SEED18, KINDS = 20261360, ("qkv", "proj", "fc1", "fc2")                      # tiles of the transformer
RESIDUALS = ("signed", "positive", "negative", "difference")
RULES = {"one": (0,), "first": (1,), "second": (2,), "difference": (3,), "either": (1, 2), "three": (1, 2, 3)}
SHARES = {"full": 0.005, "quarter": 0.00125}
WIDTHS = {"law": 0, "constant": 1}                                          # and the centre that goes with it: probe, zero
FULL = {"seed_base": 20261395, "chips": 8, "n_boot": 1000}
ALWAYS = {"model": "hermes1", "t": [1.0, 1e2, 1e4, 1e6], "corr": 0.65, "law_draws": 16, "alpha_window": 0.01, "t_primary": 1e4, "level": 0.95}
ARRAY = {"e15": {"adc_bits_data": 8, "adc_bits_ck": 10, "fs_margin": 1.1, "probe_range": 0.9, "n_learn": 512, "n_test": 256, "eval_runs": [8, 1000], "cal_runs": [40, 100], "window": 100},
         "e14": {"g_min": GMIN, "m": M, "tile": 128}}
ROWS, K, LEVELS, STORED, DESIGN, TEST, WINDOWS = 128, 8, 127, 768, 512, 256, {"use": 80, "dev": 40}
SETS = {"use": (1, 3), "dev": (11, 13)}                                     # evaluated and development arrays; keys of the draws of their devices and reads
# ---- what may differ ----
EXACT, SINGLE = 1e-9, 1e-6           # 64 and 32 bits
LAW = 2e-4                           # two integrations of the law, as in the check of E18.2
NEAR = 3e-7                          # a window that is no further from its limit can fall to either side


class Log:
    def __init__(self, path):
        self.file, self.bad = open(path, "w", encoding="utf-8"), []

    def say(self, x):
        print(x, flush=True)
        print(x, file=self.file, flush=True)

    def item(self, what, n, bad, largest=None, note=""):
        d = "" if largest is None else f"largest difference {largest:.1e}, "
        self.say(f"{what:<104s} {n:>9d} values, {d}{bad} differ{' ' + note if note else ''} {'FAIL' if bad else 'PASS'}")
        if bad:
            self.bad.append(what)


class Run:
    """Files of the run and its inputs."""

    def __init__(self, path):
        self.path, self.cfg = path, json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.plan, self.e = self.cfg["plan"], self.cfg["plan"]["e18_3"]
        self.T, self.seed, self.chips, self.smoke = self.e["t"], self.e["seed_base"], self.e["chips"], self.plan["smoke"]
        w, self.V, self.kind, self.kept, self.files = np.load(REPO / "data" / "E18" / "weights_vit_hwa.npz"), {k: [] for k in SETS}, {k: [] for k in SETS}, {}, {}
        names = [k[:-7] for k in w.files if k.endswith(".weight") and w[k].ndim > 1][1:-1]            # without patch embedding and classifier
        for m, n in enumerate(names):
            v = w[n + ".weight"].reshape(len(w[n + ".weight"]), -1).T
            at = [(i, j) for i in range(0, v.shape[0] - ROWS + 1, ROWS) for j in range(0, v.shape[1] - ROWS + 1, ROWS)]
            p = ss(SEED18, 1, m).permutation(len(at))
            for k, few in (("dev", p[:2]), ("use", p[2:4])):                                          # two tiles for the limits, the next two for the evaluation; a matrix with one tile gives it to both
                for i in sorted(few if len(at) > 1 else p):
                    v1 = np.clip(v[at[i][0]:at[i][0] + ROWS, at[i][1]:at[i][1] + ROWS].astype(float) / float(np.abs(v).max()), -1, 1)
                    self.V[k].append(np.concatenate([v1, np.clip(v1.reshape(ROWS, K, M).sum(axis=2) / M, -1, 1)], axis=1))            # with the checksum columns
                    self.kind[k].append(n.split(".")[-1])
        self.tiles = {k: sorted(int(x.stem.split("_")[1]) for x in (path / "records").glob(f"{k}_*.npz")) for k in SETS}
        self.dev_chips = self.record(self.tiles["dev"][0], "dev")["healthy"].shape[2]

    def record(self, b, k="use"):
        if (k, b) not in self.kept:
            with np.load(self.path / "records" / f"{k}_{b}.npz") as z:
                self.kept[k, b] = {x: z[x] for x in z.files}
        return self.kept[k, b]

    def signed(self, b, c, i, part, k="use"):
        """Inputs with their signs, over full scale."""
        if (k, c) not in self.files:
            self.files[k, c] = np.load(REPO / E18 / "partial" / f"{k}_{c}.npz")
        return self.files[k, c][f"{part}_{i}_{b}"] / float(LEVELS)

    def inputs(self, b, c, i, part, k="use"):
        """Inputs of the one step, of the first and of the second of two."""
        x = self.signed(b, c, i, part, k)
        return x, np.maximum(x, 0), np.maximum(-x, 0)


# ---- an array ----
def targets(V):
    return GMIN + (1 - GMIN) * np.maximum(V, 0), GMIN + (1 - GMIN) * np.maximum(-V, 0)


def design(R, b, k="use"):
    """Converter step and probe of every step; both of two steps have the larger range."""
    X, y = [x[:DESIGN] for x in R.inputs(b, 0, 0, "store", k)], R.V[k][b] * (1 - GMIN)
    q = [1.1 * float(np.abs(x @ y).max()) / 128 for x in X]
    q = [q[0], max(q[1:]), max(q[1:])]
    probes = []
    for x, s in zip(X, q):
        v = x.mean(axis=0)
        v = v / np.abs(v).max()
        probes.append(np.rint(LEVELS * v * min(1.0, 0.9 * 128 * s / float(np.abs(v @ y).max()))) / LEVELS)
    return q, probes


def factor(x, p):
    return x @ np.sign(p) / np.abs(p).sum()


def group_residual(y, q):
    """Residuals in sixteenths of a step, codes, and where a sum lies at an edge between two codes."""
    cd, ck = adc(y[:, :ROWS], q, 8), adc(y[:, ROWS:], q / 4, 10)
    return 4 * ck - cd.reshape(-1, K, M).sum(axis=2), cd, ck, at_edge(y[:, :ROWS], q).reshape(-1, K, M).any(axis=2) | at_edge(y[:, ROWS:], q / 4)


def rebuild(R, b, c, k="use"):
    """Windows of an array: residual x centre x age x window x group (or fault) x (running sum, sum of squares), and where a sum at an edge can have moved one."""
    V, (q, p), at, T, W = R.V[k][b], design(R, b, k), site(R.seed, b, c, ROWS, K), R.T if k == "use" else R.T[:1], WINDOWS[k]
    (tp, tn), g = targets(V), at["g"]
    z = np.random.default_rng(np.random.SeedSequence([R.seed, SETS[k][0], b, c]).spawn(3)[0]).standard_normal((4,) + V.shape)
    d = [(np.maximum(x + s_prog(x) * z[j], 0), drift_exponent(x, z[2 + j])) for j, x in enumerate((tp, tn))]
    cols, scale = np.r_[g * M:(g + 1) * M, ROWS + g], [s / 16 for s in q]
    out = {x: np.empty((4, 2, len(T), W, n, 2)) for x, n in (("healthy", K), ("faulty", len(FAULTS)))}
    soft = {x: np.empty((4, 2, len(T), W, n), bool) for x, n in (("healthy", K), ("faulty", len(FAULTS)))}

    def four(r, a, P):
        """Residuals of the four kinds in stored values, around both centres. r, P: of the three steps; a: factors of their probes."""
        r = [x * s for x, s in zip(r, scale)]
        m = [u[:, None] * x * s for u, x, s in zip(a, P, scale)]
        r, m = [*r, r[1] - r[2]], [*m, m[1] - m[2]]
        return [(x - y, x) for x, y in zip(r, m)]
    join = lambda e: [*e, e[1] | e[2]]  # noqa: E731
    for i, t in enumerate(T):
        rng, before = ss(R.seed, SETS[k][1], b, c, i), max(t / 2, 1.0)
        z = [rng.standard_normal((2,) + V.shape) for _ in range(3)]                                   # probe, own part of the test inferences, in use
        z[1] = R.e["corr"] * z[0] + math.sqrt(1 - R.e["corr"] ** 2) * z[1]
        G = [np.subtract(*[read_state(gp, nu, a, e) for (gp, nu), e in zip(d, x)]) for a, x in ((before, z[0]), (before, z[1]), (t, z[2]))]
        P, eP = zip(*[(x[0][0], x[3].any()) for x in (group_residual(v[None] @ G[0], s) for v, s in zip(p, q))])
        if i == 0:
            x = [v[-TEST:] for v in R.inputs(b, c, 0, "store", k)]
            n = [group_residual(v @ G[1], s) for v, s in zip(x, q)]
            w0 = [[own((v ** 2).mean(axis=0)) for v in pair] for pair in four([y[0] for y in n], [factor(v, u) for v, u in zip(x, p)], P)]            # the widths of t0
            e0 = [bool(e) for e in join([y[3].any() | e for y, e in zip(n, eP)])]
        X = R.inputs(b, c, i, "use", k)
        a, n = [factor(v, u) for v, u in zip(X, p)], [group_residual(v @ G[2], s) for v, s in zip(X, q)]
        e = join([y[3] for y in n])
        for m, pair in enumerate(four([y[0] for y in n], a, P)):
            for o in (0, 1):
                out["healthy"][m, o, i] = three(pair[o] / w0[m][o])
                soft["healthy"][m, o, i] = e[m].reshape(-1, 100, K).any(axis=1) | join(eP)[m] | e0[m]
        if k == "dev":
            continue
        # the group with the fault: its columns, in the same state
        S = [read_state(gp[:, cols], nu[:, cols], t, x[:, cols]) for (gp, nu), x in zip(d, z[2])]
        for f, name in enumerate(FAULTS):
            on, y, bit = None, [], name.split("_")
            if bit[0] != "adc":
                A, B = S[0].copy(), S[1].copy()
                line = M if name.startswith("checksum") else at["j1"]
                if name == "data_pair_open":
                    A[:, line] = B[:, line] = 0
                elif bit[-1] == "open":
                    (B if at["pol"] else A)[:, line] = 0
                else:
                    r, h = (at["i8"], at["j8"]) if name == "data_group8_stuck" else (np.array([at["i1"]]), np.array([line]))
                    v = tp[r, cols[h]]
                    A[r, h] = np.where(v - GMIN < 1 - v, 1.0, GMIN)                                   # the end of the range that is further away
                on = np.unique(h) if bit[-1] == "stuck" else np.array([line])
                D = (A - B)[:, on]
            for v, s, m in zip(X, q, n):
                cd, ck, e = m[1][:, g * M:(g + 1) * M].copy(), m[2][:, g], np.zeros(len(v), bool)
                if on is None:
                    cd[:, at["j1"]] = set_bit(cd[:, at["j1"]], int(bit[1]), int(bit[2]))
                elif on[0] == M:
                    u = v @ D
                    ck, e = adc(u[:, 0], s / 4, 10), at_edge(u[:, 0], s / 4)
                else:
                    u = v @ D
                    cd[:, on], e = adc(u, s, 8), at_edge(u, s).any(axis=1)
                y.append((4 * ck - cd.sum(axis=1), e))
            e = join([v[1] for v in y])
            for m, pair in enumerate(four([v[0][:, None] for v in y], a, [x[[g]] for x in P])):
                for o in (0, 1):
                    out["faulty"][m, o, i, :, f] = three(pair[o] / w0[m][o][g])[:, 0]
                    soft["faulty"][m, o, i, :, f] = e[m].reshape(-1, 100).any(axis=1) | soft["healthy"][m, o, i, :, g]
    return out, soft, at["g"], [q[0], q[1]]


def law(R, b, chips):
    """Width of the law over that of t0: residual x centre x age x chip."""
    V, (q, p) = R.V["use"][b], design(R, b)
    group = lambda y: y[..., ROWS:] - y[..., :ROWS].reshape(*y.shape[:-1], K, M).mean(axis=-1)  # noqa: E731
    move = np.zeros((len(R.T), 4))                                                                    # mean square of the change since the renewal: signed, positive, negative, difference
    for step in (0, 1):
        on = [p[0]] if step == 0 else p[1:]
        for j in range(R.e["law_draws"]):
            r1, r2 = [np.random.default_rng(x) for x in np.random.SeedSequence([R.seed, 5, step, b, j]).spawn(2)]
            z = r1.standard_normal((4,) + V.shape)
            d = [(np.maximum(g + s_prog(g) * z[k], 0), drift_exponent(g, z[2 + k])) for k, g in enumerate(targets(V))]

            def probed(t):
                e = r2.standard_normal((2,) + V.shape)
                return group(np.array(on) @ (read_state(*d[0], t, e[0]) - read_state(*d[1], t, e[1])))
            for i, t in enumerate(R.T):
                c = probed(t) - probed(max(t / 2, 1.0))
                m = (c ** 2).mean(axis=1)
                move[i] += [m[0], 0, 0, 0] if step == 0 else [0, *m, ((c[0] - c[1]) ** 2).mean()]
    move /= R.e["law_draws"]
    out = np.empty((4, 2, len(R.T), len(chips)))
    for i, t in enumerate(R.T):
        m, x = [np.interp(V, GRID, y) for y in moments(t)]
        mu, va = group(m), x[:, ROWS:] + x[:, :ROWS].reshape(ROWS, K, M).sum(axis=2) / M ** 2
        spread = lambda Z: float(np.mean((((Z.T @ Z / len(Z)) @ mu) * mu).sum(axis=0) + np.mean(Z ** 2, axis=0) @ va))  # noqa: B023, E731
        for k, c in enumerate(chips):
            X = R.inputs(b, c, i, "store")
            for o in (0, 1):
                a = [factor(v, u) * (o == 0) for v, u in zip(X, p)]
                r = [np.mean(u * u) for u in a]
                for n in range(3):
                    out[n, o, i, k] = spread(X[n] - np.outer(a[n], p[n])) + r[n] * move[i, n] + (1 + r[n]) * q[n] ** 2 / 96
                _, d1, d2, d12 = move[i]
                out[3, o, i, k] = spread(X[0] - np.outer(a[1], p[1]) + np.outer(a[2], p[2])) + r[1] * d1 + r[2] * d2 - np.mean(a[1] * a[2]) * (d1 + d2 - d12) \
                    + (2 + r[1] + r[2]) * q[1] ** 2 / 96
    return np.sqrt(out / out[:, :, :1])


# ---- A ----
def check_plan(R, L):
    known = {k: v for k, v in R.cfg["input_sha256"].items() if not R.smoke or k.startswith(("data", "results", "src"))}
    L.item("A hashed inputs of config.json equal the files or a version of them in the history", len(known), sum(not (v and same_version(REPO, k, v)) for k, v in known.items()))
    files = [f"{E17}/config.json"] + [f"{E18}/partial/{k}_{c}.npz" for k, n in (("use", R.chips), ("dev", R.dev_chips)) for c in range(n)]
    L.item("A hashes of the files with the input codes of every chip are there", len(files) - 1, sum(k not in known for k in files[1:]))
    x = [R.plan["residuals"] == list(RESIDUALS), [[k, [RESIDUALS.index(v) for v in r]] for k, r in R.plan["rules"]] == [[k, list(v)] for k, v in RULES.items()],
         R.plan["widths"] == list(WIDTHS), R.plan["shares"] == SHARES, R.plan["faults"] == FAULTS, list(R.plan["runs"]) == [E17, E18], R.cfg["config"] == R.e]
    want = ALWAYS | ({} if R.smoke else FULL)
    L.item("A plan: seed, ages, chips, correlation, law, replicates; residuals, rules, widths, shares, faults; array of E15", len(want) + len(x) + sum(map(len, ARRAY.values())),
           sum(R.e[k] != v for k, v in want.items()) + x.count(False) + sum(R.plan[k][j] != w for k, v in ARRAY.items() for j, w in v.items()))
    bad = 0 if R.smoke or (R.dev_chips == 8 and all(R.tiles[k] == list(range(len(R.V[k]))) for k in SETS)) else 1                  # a formal run has every tile and eight development chips
    for b in R.tiles["use"]:
        z, shape = R.record(b), (4, 2, len(R.T), R.chips)
        want = {"healthy": (*shape, WINDOWS["use"], K, 2), "faulty": (*shape, WINDOWS["use"], len(FAULTS), 2), "rho": shape, "group": (R.chips,), "step": (2,)}
        bad += len(set(want) ^ set(z)) + sum(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in want.items() if k in z)
        bad += [int(g) for g in z["group"]] != [site(R.seed, b, c, ROWS, K)["g"] for c in range(R.chips)]
    for b in R.tiles["dev"]:
        z = R.record(b, "dev")
        bad += set(z) != {"healthy"} or z["healthy"].shape != (4, 2, R.dev_chips, WINDOWS["dev"], K, 2) or not np.isfinite(z["healthy"]).all()
    L.item("A records: every tile and development tile, shapes, finite values, group with the fault", sum(map(len, R.tiles.values())), int(bad))
    s, r = [], []
    for b in R.tiles["use"]:
        f = REPO / E182 / "records" / f"vit_{b}.npz"
        with np.load(f) as z:
            old, new = z["step"], R.record(b)["step"]
        q = 1.1 * float(np.abs(np.maximum(-R.signed(b, 0, 0, "store")[:DESIGN], 0) @ R.V["use"][b]).max()) * (1 - GMIN) / 128
        s, r = s + [old[0], max(old[2], q)], r + [*new]
    d = np.abs(np.array(s) / np.array(r) - 1)
    L.item("A converter steps: those of E18.2 with the signs; the larger one of its positive part and the negative part", d.size, int((d > EXACT).sum()), d.max())


# ---- B ----
def check_development(R, L, chips_of):
    n = {name: [0, 0, 0, 0.0] for name in RESIDUALS}
    for b, chips in chips_of.items():
        for c in chips:
            mine, soft, *_ = rebuild(R, b, c, "dev")
            d = np.abs(mine["healthy"][:, :, 0] - R.record(b, "dev")["healthy"][:, :, c]) / np.maximum(np.abs(mine["healthy"][:, :, 0]), 1e-3)
            for k, name in enumerate(RESIDUALS):
                off, e = ~(d[k] <= SINGLE), soft["healthy"][k, :, 0][..., None]
                n[name] = [n[name][0] + off.size, n[name][1] + int((off & ~e).sum()), n[name][2] + int((off & e).sum()), max(n[name][3], float(np.where(off & e, 0, d[k]).max()))]
    for name, x in n.items():
        L.item(f"B {len(chips_of)} development tiles, {sum(map(len, chips_of.values()))} arrays, t0: healthy windows, {name}, both centres", x[0], x[1], x[3], f"({x[2]} from a sum at an edge)" if x[2] else "")


def check_arrays(R, L, chips_of):
    seen, laws, tiles = {}, [], sorted(chips_of)
    for b in tiles:
        z = R.record(b)
        for c in chips_of[b]:
            mine, soft, g, q = rebuild(R, b, c)
            for what in ("healthy", "faulty"):
                rec = z[what][:, :, :, c]
                d = np.abs(mine[what] - rec) / np.maximum(np.abs(mine[what]), 1e-3)
                for k, name in enumerate(RESIDUALS):
                    n = seen.setdefault((what, name), [0, 0, 0, 0.0])
                    e = soft[what][k][..., None] & (d[k] > SINGLE)
                    off = ~(d[k] <= SINGLE)
                    n[0], n[1], n[2], n[3] = n[0] + off.size, n[1] + int((off & ~e).sum()), n[2] + int((off & e).sum()), max(n[3], float(np.where(e, 0, d[k]).max()))
            n = seen.setdefault("step", [0, 0, 0, 0.0])
            d = np.abs(np.array(q) / z["step"] - 1)
            n[0], n[1], n[3] = n[0] + 2, n[1] + int((d > EXACT).sum()), max(n[3], d.max())
        laws.append(np.abs(law(R, b, chips_of[b]) / z["rho"][..., chips_of[b]] - 1))
    n = seen.pop("step")
    where = f"B {len(tiles)} tiles, {sum(map(len, chips_of.values()))} arrays"
    L.item(f"{where}: converter steps", n[0], n[1], n[3])
    for (what, name), n in seen.items():
        L.item(f"{where}: {'healthy windows' if what == 'healthy' else 'group with a fault, 13 faults'}, {name}, both centres", n[0], n[1], n[3], f"({n[2]} from a sum at an edge)" if n[2] else "")
    laws = np.concatenate(laws, axis=-1)
    for k, name in enumerate(RESIDUALS):
        L.item(f"{where}: width of the law over that of t0, {name}, both centres", laws[k].size, int((~(laws[k] <= LAW)).sum()), laws[k].max())


# ---- C ----
class Tables:
    """Every table from the records; near: every limit after t0 raised by this share."""

    def __init__(self, R, near=0.0):
        self.R, self.near, self.B = R, near, R.e["n_boot"]
        self.kind, self.dkind = [np.array([R.kind[k][b] for b in R.tiles[k]]) for k in ("use", "dev")]
        self.Wd, self.W = draws(list(self.dkind), self.B, R.seed, 11, 0), draws(list(self.kind), self.B, R.seed, 11, 1)
        self.rates, self.detection, self.v = {}, {}, {}
        for width, o in WIDTHS.items():
            self.width(width, o)
        self.claims()

    def ends(self, v):
        a = (1 - self.R.e["level"]) / 2
        return [float(v[0]), *np.quantile(v[1:], [a, 1 - a])]

    def mean(self, h):
        """Replicates of a mean over the tiles, each counted once."""
        return (self.W * h).sum(axis=-1) / self.W.sum(axis=-1)

    @staticmethod
    def top(W, v, on, of, shares):
        """Per replicate and share the smallest of the values v (from the tiles of) with at most this share of them above it."""
        W, n, i = W[:, on], np.bincount(of, minlength=len(on)), np.argsort(v, kind="stable")[::-1]
        total, m = W @ n, max(len(v) // 20, 1)
        while True:                                                                                   # the largest values are enough, unless a replicate leaves most of them out
            c = W[:, of[i[:m]]].cumsum(axis=1)
            k = [(c <= s * total[:, None] + 1e-9).sum(axis=1) for s in shares]
            if max(x.max() for x in k) < m:
                return [v[i[x]] for x in k]
            m = min(2 * m, len(v))

    def width(self, width, o):
        R, z, dev = self.R, [self.R.record(b) for b in self.R.tiles["use"]], [self.R.record(b, "dev")["healthy"][:, o] for b in self.R.tiles["dev"]]
        shares = sorted({s / n for s in SHARES.values() for n in (1, 2, 3)})
        lim = np.empty((self.B + 1, len(z), 4, 2, len(shares)))                                       # replicate x tile x residual x sum x share
        groups = [np.nonzero(self.kind == k)[0] for k in dict.fromkeys(self.kind)]
        for on in groups:
            of = np.nonzero(self.dkind == self.kind[on[0]])[0]
            for k in range(4):
                for j in (0, 1):
                    x = [dev[b][k, ..., j].astype(float).ravel() for b in of]
                    v = self.top(self.Wd, np.concatenate(x), of, np.repeat(np.arange(len(of)), [len(y) for y in x]), shares)
                    lim[:, on, k, j] = np.stack(v, axis=-1)[:, None]
        for i, t in enumerate(R.T):
            s = [np.stack([r["rho"][:, o, i], r["rho"][:, o, i] ** 2], axis=-1) if width == "law" else np.ones((4, R.chips, 2)) for r in z]
            H = [(r["healthy"][:, o, i] / x[:, :, None, None]).reshape(4, -1, 2) for r, x in zip(z, s)]             # residual x window x sum
            F = [np.moveaxis(r["faulty"][:, o, i] / x[:, :, None, None], 3, 0).reshape(len(FAULTS), 4, -1, 2) for r, x in zip(z, s)]
            for rule, parts in RULES.items():
                parts = list(parts)
                stat = lambda x: np.moveaxis(x[..., parts, :, :], -3, -2).reshape(*x.shape[:-3], x.shape[-2], -1)  # noqa: B023, E731    window x (residual, sum)
                h, f, L = [stat(x) for x in H], [stat(x) for x in F], {}
                for name, share in SHARES.items():
                    L[name] = lim[..., shares.index(share / len(parts))][:, :, parts].reshape(self.B + 1, len(z), -1) * (1 + self.near * (i > 0))
                    v = self.mean(np.stack([self.above(x, L[name][:, b]) for b, x in enumerate(h)], axis=1))
                    self.rates[rule, width, t, name] = self.ends(v)
                    self.v["rate", rule, width, t, name] = v
                # `matched`: one factor per kind on the width, so that the running sum takes it once and the sum of squares twice; limits of the sample in every replicate
                l0 = lim[0][..., shares.index(SHARES["full"] / len(parts))][:, parts].reshape(len(z), -1)
                over = lambda x, b: np.maximum(x[..., ::2] / l0[b, ::2], np.sqrt(x[..., 1::2] / l0[b, 1::2])).max(axis=-1)  # noqa: B023, E731
                L["matched"] = np.empty((self.B + 1, len(z), 1))
                for on in groups:
                    x = [over(h[b], b) for b in on]
                    a = self.top(self.W, np.concatenate(x), on, np.repeat(np.arange(len(on)), [len(y) for y in x]), [R.e["alpha_window"]])[0]
                    L["matched"][:, on] = a[:, None, None] * (1 + self.near)
                for name, x in L.items():
                    y = [over(v, b)[..., None] for b, v in enumerate(f)] if name == "matched" else f
                    v = {a: self.mean(np.stack([self.above(v[n], x[:, b]) for b, v in enumerate(y)], axis=1)) for n, a in enumerate(FAULTS)}
                    v["nine"] = np.mean([v[FAULTS[n]] for n in NINE], axis=0)
                    self.detection.update({(rule, width, t, name, a): self.ends(y) for a, y in v.items()})
                    self.v.update({("found", rule, width, t, name, a): v[a] for a in ("data_line_open", "nine")})

    def above(self, x, L):
        """Share of the windows (rows of x) of which one value exceeds its limit, per replicate."""
        lo, hi = L.min(axis=0), L.max(axis=0)
        sure = (x > hi).any(axis=1)
        some = x[~sure & (x > lo).any(axis=1)]
        n = np.full(len(L), float(sure.sum()))
        if len(some):
            n += (some[None] > L[:, None]).any(axis=2).sum(axis=1)
        return n / len(x)

    def claims(self):
        t = self.R.e["t_primary"]
        f = lambda rule, a: self.v["found", rule, "law", t, "matched", a]  # noqa: E731
        est = {"P1": f("either", "data_line_open") - f("one", "data_line_open"), "P2": f("either", "data_line_open") - f("first", "data_line_open"),
               "P3": f("either", "nine") - f("one", "nine"), "P4": f("three", "nine") - f("either", "nine"), "P5": self.v["rate", "either", "law", t, "full"] - 0.01}
        est = {k: np.round(v, 12) for k, v in est.items()}
        p = {k: max(2 / self.B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k, v in est.items()}
        self.primary, self.p, h = {k: self.ends(v) for k, v in est.items()}, {}, 0.0
        for n, k in enumerate(sorted(p, key=lambda k: p[k])):
            h = max(h, min(1.0, p[k] * (len(p) - n)))
            self.p[k] = [p[k], h]


def check_tables(R, L):
    mine = [Tables(R)]
    key = {"rates": lambda r: (r["rule"], r["width"], float(r["t_rel"]), r["limits"]), "detection": lambda r: (r["rule"], r["width"], float(r["t_rel"]), r["limits"], r["fault"]),
           "primary": lambda r: r["id"], "p": lambda r: r["id"]}
    cols = {"rates": ("windows_reported", "lo", "hi"), "detection": ("found", "lo", "hi"), "primary": ("estimate", "lo", "hi"), "p": ("p_at_most", "p_holm")}
    says = {"rates": "rates.csv: healthy windows reported with their intervals", "detection": "detection.csv: faults reported with their intervals",
            "primary": "primary.csv: claims with their intervals", "p": "primary.csv: p values, Holm"}
    for name in key:
        rows, want = table(R.path / f"{'primary' if name == 'p' else name}.csv"), getattr(mine[0], name)
        k = [key[name](r) for r in rows]
        lost, both = len(set(k) ^ set(want)) + len(k) - len(set(k)), [(i, r) for i, r in zip(k, rows) if i in want]
        a, b = np.array([want[i] for i, _ in both], float), np.array([[float(r[c]) for c in cols[name]] for _, r in both])
        d = np.abs(a - b)
        off, soft = ~(d <= EXACT), np.zeros(a.shape, bool)
        if off.any() and name != "p":
            if len(mine) == 1:
                mine += [Tables(R, x) for x in (NEAR, -NEAR)]
            y = np.array([[getattr(t, name)[i] for i, _ in both] for t in mine], float)
            later = np.array([name == "primary" or i[2] > R.T[0] or i[3] == "matched" for i, _ in both])               # at t0 the values are compared as they are in the records
            soft = off & later[:, None] & (b >= y.min(axis=0) - EXACT) & (b <= y.max(axis=0) + EXACT)
        L.item(f"C {says[name]}", a.size, int((off & ~soft).sum()) + lost, np.where(soft, 0, d).max() if d.size else 0.0, f"({int(soft.sum())} from a window at its limit)" if soft.any() else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--chips", type=int, default=3, help="chips per tile that are rebuilt on a formal run")
    a, t0 = ap.parse_args(), time.time()
    R = Run(Path(a.run).resolve())
    L = Log(R.path / "independent_check.txt")
    check_plan(R, L)
    n = R.chips if R.smoke else min(a.chips, R.chips)
    check_arrays(R, L, {b: sorted({(b + k * R.chips // n) % R.chips for k in range(n)}) for b in R.tiles["use"]})
    check_development(R, L, {b: list(range(R.dev_chips)) if R.smoke else [b % R.dev_chips] for b in R.tiles["dev"]})
    L.say(f"  {time.time() - t0:.0f} s")
    check_tables(R, L)
    L.say(f"  {time.time() - t0:.0f} s")
    L.say(f"OVERALL {'FAIL' if L.bad else 'PASS'}")
    return int(bool(L.bad))


if __name__ == "__main__":
    sys.exit(main())
