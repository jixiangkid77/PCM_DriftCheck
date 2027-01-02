#!/usr/bin/env python3
"""Independent check of an E17.20 run, written from experiments/E17.20/E17_20_protocol.md and the plan; the experiment code is not used. Tiles, devices, draws and
sites are those of the check of E17.15, the moments of a pair of devices those of the check of E17.18, quantiles and window sums those of the check of E17.12. The
reads of a renewal, the 36 faults in them, the noise of the conversions and the four values of the row reads are written again here.

  A  plan against the protocol, hashed inputs, shape of the records, group with the fault
  B  renewals rebuilt from the draws and the stored input codes, every age: every tile of the evaluation on --chips of its chips, the chips in turn: the four values
     of the row reads, the level of the group of the site and the largest level, without a fault and with every fault, for every converter model; in the
     transformer the reported windows of the band, fault after and before the renewal. Every development tile on its eight chips (levels) and with four of its
     new arrays (values of the row reads). A sum at the edge between two codes can fall to either side: values of an array that has such a sum are counted apart
  C  the records against those of earlier runs, every array: levels with ideal converters of E17.18; reported windows of E18 (13 faults, after), E17.15 (the same,
     before) and E18.5 (faults of a row, after)
  D  every table from the records, with intervals, p values and Holm

    python experiments/E17.20/independent/e1720_check.py results/E17.20/<runstamp> [--chips 4] [--workers 2]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2", "E17.11", "E17.12", "E17.15", "E17.18", "E18")]
import e18_check as c18  # noqa: E402
from e17_check import GMIN, draws, drift_exponent, read_state, s_prog, set_bit, site, ss  # noqa: E402
from e1711_check import LIMIT, Log, between, compare, rows_once, table  # noqa: E402
from e1712_check import ends, own, top, windows  # noqa: E402
from e1712_check import FAULTS as THIRTEEN  # noqa: E402
from e1715_check import ResNet, Transformer  # noqa: E402
from e1718_check import GRID, Seen, claims, moments, three  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "results/E17/20261224_2358", "E17.2": "results/E17.2/20261225_1413", "E17.6": "results/E17.6/20261225_1704", "E18": "results/E18/20261228_0318", "E17.9": "results/E17.9/20261229_0121",
        "E17.15": "results/E17.15/20261230_0054", "E17.18": "results/E17.18/20261230_2002"}
E185 = "results/E18.5/20261229_2217"                                         # faults of a row in the transformer; not read by the run
FULL = {"n_boot": 1000, "dev_draws": 64}
ALWAYS = {"seed_base": 20261520, "t": [1.0, 1e2, 1e4, 1e6], "n_test": 32, "alpha_rows": 0.01, "zero_limit": 2.5, "alpha_check": 0.001, "t_primary": 1e4, "found": 0.9, "found_one": 0.5, "level": 0.95}
BITS = [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
NINE = ["data_line_open", *BITS]
ROW_FAULTS = ["word_line_open", "word_line_break", "dac_7_1", "dac_7_0", "dac_6_0", "dac_6_1"]
FAULTS = ["data_line_open", "data_line_half", "data_pair_open", "data_dead", "data_short", "data_device_stuck", "data_group8_stuck", *BITS, "offset_1", "offset_2", "offset_4", "offset_8", "gain_5", "gain_20",
          "checksum_line_open", "checksum_pair_open", "checksum_device_stuck", "ckadc_9_1", "ckadc_8_1", "ckadc_7_1", "ckadc_6_1", *ROW_FAULTS[:4], "two_lines_open", "line_and_adc_5_1", *ROW_FAULTS[4:]]
CASES = [None, *FAULTS]
ARMS, MEANS = [["ideal", 0.0, 1], ["noise_1", 1.0, 1], ["noise_1", 1.0, 4], ["noise_1", 1.0, 16]], (1, 4, 16)
VALUES, COMPARED, WHEN, ZERO_READS, SHARE, CORR = ["row", "cell", "column", "zero"], ["rows", "inferences", "both"], ["after", "before"], 16, 0.00125, 0.65
ROWS, M, WINDOWS, FEW = 128, 16, 80, ALWAYS["n_test"]
T, SEED = ALWAYS["t"], ALWAYS["seed_base"]
CHIPS, NETS = {"resnet": 16, "vit": 8}, ("resnet", "vit")

# ---- what may differ ----
EXACT, SINGLE = 1e-9, 1e-6        # 64 and 32 bits
EDGE = 1e-9                       # a sum is at the edge between two codes if it is less than this from it, in steps
NEAR = (LIMIT, 0.0, -LIMIT)       # a value or a window that is no further than a few roundings to 32 bits from its limit can fall to either side
OPEN = ("experiments/E17.20/E17_20_protocol.md", "experiments/E17.20/independent/e1720_check.py")     # files that are still written at the time of a smoke run
NEW_ARRAYS = 4                    # new arrays of every development tile that are rebuilt


# ---- an array in a renewal ----
class Renewal:
    """The reads of an array: codes of the probe, of the test inferences, of the zero input and of the rows, with a fault and with noise in the conversions, and what
    is computed from them. A: a tile of the check of E17.15. signed: inputs in two's complement (transformer)."""

    def __init__(self, A, signed):
        C, K = A.C, A.C // M
        self.A, self.signed, self.C, self.K, self.q, self.at, self.edge = A, signed, C, K, A.q, A.at, False
        self.V = np.concatenate([A.V, A.V.reshape(ROWS, K, M).mean(axis=2)], axis=1)                  # stored values; a checksum column has the mean of its group
        self.T = (1 - GMIN) * self.V
        self.step, self.end = np.repeat([A.q, A.q / 4], [C, K]), np.repeat([128, 512], [C, K])
        self.ref = float(np.abs(A.p @ self.T[:, :C]).sum())
        self.signs = np.array([1.0, -1.0] if signed else [1.0])
        self.alone = self.signs[:, None, None, None] * np.eye(ROWS)                                   # every row alone: sign x 1 x row x input

    def driven(self, x, f):
        """Inputs that reach the array in place of x."""
        if f != "word_line_open" and not (f or "").startswith("dac"):
            return x
        x, i, full = x.copy(), self.at["i1"], 127 if self.signed else 255
        if f == "word_line_open":
            x[..., i] = 0
            return x
        k, bit = np.rint(x[..., i] * full).astype(int) & 255, 1 << int(f[4])
        k = k | bit if f[6] == "1" else k & ~bit
        x[..., i] = (np.maximum(np.where(k > 127, k - 256, k), -127) if self.signed else k) / full
        return x

    def devices(self, state, f, cols):
        """Differences of the two polarities in the columns cols; with a fault of one group these are its 16 data columns and its checksum column."""
        P, N = [s[:, cols] for s in state]
        if f == "word_line_break":
            P, N = P.copy(), N.copy()
            P[self.at["i1"], self.C:] = N[self.at["i1"], self.C:] = 0                                 # the row ends before the checksum columns
        if f is None or f in ROW_FAULTS:
            return P - N
        at, one, j = self.at, (P, N)[self.at["pol"]], M if f.startswith("checksum") else self.at["j1"]
        if f in ("data_line_open", "checksum_line_open", "two_lines_open", "line_and_adc_5_1"):
            one[:, j] = 0
            if f == "two_lines_open":
                one[:, at["j2"]] = 0
        elif f == "data_line_half":
            one[ROWS // 2:, j] = 0
        elif f.endswith("pair_open"):
            P[:, j] = N[:, j] = 0
        elif f.endswith("stuck"):
            i, j = (at["i8"], at["j8"]) if f == "data_group8_stuck" else (np.array([at["i1"]]), np.array([j]))
            v = self.A.tp[i, cols[j]]
            P[i, j] = np.where(v - GMIN < 1 - v, 1.0, GMIN)                                           # the end of the range that is further away
        return P - N

    def codes(self, x, state, f=None, noise=None, sound=None):
        """Codes of the reads x. noise: of every conversion, in steps of the data converters. sound: codes without the fault, from which a fault of one group takes
        the other columns."""
        every, at = sound is None or f in ROW_FAULTS, self.at
        cols = np.arange(self.C + self.K) if every else np.r_[at["g"] * M:(at["g"] + 1) * M, self.C + at["g"]]
        y = self.driven(x, f) @ self.devices(state, f, cols)
        kind, *v = (f or "none").split("_")
        if f == "data_short":
            y[..., [at["j1"], at["near"]]] = (y[..., at["j1"]] + y[..., at["near"]])[..., None] / 2
        elif kind == "offset":
            y[..., at["j1"]] += int(v[0]) * self.q
        elif kind == "gain":
            y[..., at["j1"]] *= 1 - int(v[0]) / 100
        if noise is not None:
            y = y + self.q * noise[..., cols]
        y = y / self.step[cols]
        self.edge |= bool((np.abs(y - np.floor(y) - 0.5) < EDGE).any())
        c = np.clip(np.rint(y), -self.end[cols], self.end[cols] - 1)
        if f == "data_dead":
            c[..., at["j1"]] = 0
        elif kind == "adc":
            c[..., at["j1"]] = set_bit(c[..., at["j1"]], int(v[0]), int(v[1]))
        elif f == "line_and_adc_5_1":
            c[..., at["j2"]] = set_bit(c[..., at["j2"]], 5, 1)
        elif kind == "ckadc":
            c[..., M] = set_bit(c[..., M], int(v[0]), int(v[1]), 10)
        if every:
            return c
        out = sound.copy()
        out[..., cols] = c
        return out

    def factor(self, probe):
        """Summed magnitude of the outputs expected for the probe over that of the outputs read."""
        s = float(np.abs(probe[0, :self.C]).sum()) * self.q
        return self.ref / s if s > 0 else 1.0

    def row_values(self, k, zero, rows):
        """The four values of the row reads. k: factor of the probe; zero: codes of the zero input; rows: codes of the rows, sign x read x row x column."""
        T, C = self.T, self.C
        D = self.signs[:, None, None] * k * rows.mean(axis=1) * self.step - T
        w = (T[:, :C] ** 2).sum(axis=1)
        some, W = w > 0, np.where(w > 0, w, 1.0)
        gain = (D[..., :C] * T[:, :C]).sum(axis=-1) / W                                               # sign x row; a row without weights has the gain 0
        error = np.sqrt((((D[..., :C] - gain[..., None] * T[:, :C]) * T[:, :C]) ** 2).sum(axis=-1)) / W
        row = np.abs(gain - np.median(gain, axis=1, keepdims=True)) / np.maximum(error, 1e-3)
        D = D.mean(axis=0)
        rms = np.sqrt((D[:, :C] ** 2).mean())
        z = np.abs(T[:, :C] @ zero[:, :C].mean(axis=0))[some] / np.sqrt(w[some])
        return [row.max(), np.abs(D).max() / rms, np.sqrt((D ** 2).mean(axis=0).max()) / rms, z.max()]

    def size(self, age, x, rough):
        """Error that the variance law gives for the test inferences x of a renewal at this age, data columns and checksum columns; rough: noise of a conversion."""
        h, w = [np.interp(self.V, GRID, m) for m in moments(age)]
        k = self.ref / float(np.abs(self.A.p @ h[:, :self.C]).sum())
        d = (k * (x @ h) - x @ self.T) ** 2 + k * k * ((x * x) @ w)
        return [np.sqrt(d[:, part].mean() + k * k * (s * s / 12 + rough ** 2)) for part, s in ((slice(0, self.C), self.q), (slice(self.C, None), self.q / 4))]

    def level(self, k, exact, test, size):
        """Largest error of a group over the size of its kind."""
        e = np.sqrt(((k * test * self.step - exact) ** 2).mean(axis=0))
        return np.maximum(e[:self.C].reshape(self.K, M).max(axis=1) / size[0], e[self.C:] / size[1])

    def residual(self, c, g=None):
        """Checksum output minus the mean of the group, in units of the stored range: of every group or of the group g."""
        r = (c[..., self.C:] / 4 - c[..., :self.C].reshape(*c.shape[:-1], self.K, M).mean(axis=-1)) * self.q
        return r if g is None else r[..., g]


def noises(rng, W, signs, test=True):
    """Noise of the conversions in the order of the protocol."""
    z = {"probe": rng.standard_normal((1, W))}
    if test:
        z["test"] = rng.standard_normal((FEW, W))
    return z | {"zero": rng.standard_normal((ZERO_READS, W)), "rows": rng.standard_normal((signs, max(MEANS), ROWS, W), dtype=np.float32)}


def reads_of_rows(R, probed, rows, z, sound, f=None):
    """Codes and values of the probe, the zero input and the rows for the converter models: values (model x value), factors and codes of the ideal converters and of
    those with noise. probed, rows: the two read states. sound: the codes without the fault."""
    out, k, kept = [], [], []
    for j, n in enumerate((None, z)):
        c = [R.codes(x, s, f, n and n[what], sound and sound[j][what]) for what, x, s in (("probe", R.A.p[None], probed), ("zero", np.zeros((ZERO_READS, ROWS)), rows), ("rows", R.alone, rows))]
        kept.append(dict(zip(("probe", "zero", "rows"), c)))
        k.append(R.factor(c[0]))
        out += [R.row_values(k[j], c[1], c[2][:, :m]) for m in (MEANS if n else (1,))]
    return out, k, kept


def evaluation(X, net, b, d, rho, lim):
    """Every record of tile b on chip d of the evaluation, and the ages and cases at which a sum lies at an edge: in the renewal, and in the windows or what they rest on.
    rho: width of the law over that of t0 per age; lim: limits of the band."""
    n, A = NETS.index(net), X.tile(X, 1, b, d)
    R = Renewal(A, net == "vit")
    W, g, a_, c_ = R.C + R.K, A.at["g"], len(T), len(CASES)
    out = {"values": np.empty((a_, c_, len(ARMS), 4)), "level": np.empty((a_, c_, len(ARMS))), "level_any": np.empty((a_, c_, len(ARMS))), "windows": np.zeros((3, a_, c_, 2), int)}
    edge, w0 = np.zeros((2, a_, c_), bool), None
    for i, t in enumerate(T):
        before, S, x = max(t / 2, 1.0), A.reads(i), A.x[i]
        rng = ss(SEED, 1, n, b, d, i)
        first, z = rng.standard_normal((2, ROWS, R.C)), rng.standard_normal((2, ROWS, W))
        if net == "vit":
            z[:, :, :R.C] = first
        rows = [read_state(*A.d[p], before, z[p]) for p in (0, 1)]
        z, few = noises(ss(SEED, 2, n, b, d, i), W, len(R.signs)), x[:FEW]
        exact, sizes = few @ R.T, [R.size(before, few, s * R.q) for s in (0, 1)]
        sound = tested = used = None
        R.edge = False
        if net == "vit":
            all_, Xu = R.codes(x, S[1]), A.inputs(i, "use")
            centre = R.residual(R.codes(A.p[None], S[0]))[0]
            w0 = own(((R.residual(all_) - A.over(x)[:, None] * centre) ** 2).mean(axis=0))[g] if i == 0 else w0
            edge[1, i] = R.edge
        for c, f in enumerate(CASES):
            R.edge = False
            v, k, codes = reads_of_rows(R, S[0], rows, z, sound, f)
            test = [R.codes(few, S[1], f, n_, tested and tested[j]) for j, n_ in enumerate((None, z["test"]))]
            lev = [R.level(k[j], exact, test[j], sizes[j]) for j in (0, 1)]
            out["values"][i, c] = v
            out["level"][i, c], out["level_any"][i, c] = [[u[0], *[u[1]] * 3] for u in ([y[g] for y in lev], [y.max() for y in lev])]
            edge[0, i, c] = R.edge
            if net == "vit":                                                                          # the band in use, ideal converters
                y = R.codes(Xu, S[2], f, None, used)
                r, a = R.residual(y, g), A.over(R.driven(Xu, f) if f and f.startswith("dac") else Xu)
                for j, P in enumerate((centre[g], R.residual(codes[0]["probe"], g)[0])):
                    s = windows(((r - a * P) / w0)[:, None])[:, 0] / [rho[i], rho[i] ** 2]
                    out["windows"][:, i, c, j] = [(s > np.asarray(lim) * (1 + near)).any(axis=1).sum() for near in NEAR]
                used = y if f is None else used
            if f is None:
                sound, tested = codes, test
            edge[1, i, c] |= R.edge
    edge |= edge[:, :, :1]                                                                            # a fault of one group leaves the other columns as they are
    edge[1] |= edge[1, :1, :1]                                                                        # the width of t0
    return out, edge


def levels(X, net, b, d):
    """Levels of every group of development tile b on chip d at t0, group x converter model, and whether a sum lies at an edge."""
    A = X.tile(X, 0, b, d)
    R, S, x, rng = Renewal(A, net == "vit"), A.reads(0), A.x[0][:FEW], ss(SEED, 5, NETS.index(net), b, d)
    z, out = [rng.standard_normal((m, R.C + R.K)) for m in (1, FEW)], []
    for s in (0, 1):
        k = R.factor(R.codes(A.p[None], S[0], None, z[0] if s else None))
        out.append(R.level(k, x @ R.T, R.codes(x, S[1], None, z[1] if s else None), R.size(1.0, x, s * R.q)))
    return np.stack([out[0], *[out[1]] * 3], axis=1), R.edge


def new_array(X, net, b, d):
    """Values of the row reads of the d-th new array of development tile b, age x converter model x value, and the ages at which a sum lies at an edge."""
    n, A = NETS.index(net), X.tile(X, 0, b, 0)
    R = Renewal(A, net == "vit")
    W, tn = R.C + R.K, GMIN + (1 - GMIN) * np.maximum(-R.V, 0)
    z = np.random.default_rng(np.random.SeedSequence([SEED, 3, n, b, d]).spawn(3)[0]).standard_normal((4, ROWS, W))
    devices, out, edge = [(np.maximum(g + s_prog(g) * z[p], 0), drift_exponent(g, z[2 + p])) for p, g in enumerate((A.tp, tn))], [], []
    for i, t in enumerate(T):
        R.edge, rng = False, ss(SEED, 4, n, b, d, i)
        S = [[read_state(*devices[p], max(t / 2, 1.0), e[p]) for p in (0, 1)] for e in [rng.standard_normal((2, ROWS, W)) for _ in range(2)]]
        out.append(reads_of_rows(R, *S, noises(rng, W, len(R.signs), test=False), None)[0])
        edge.append(R.edge)
    return np.array(out), np.array(edge)


# ---- B ----
HERE = {}                                                                    # of a process: networks, folder of the run


def start(run):
    HERE.update(run=Path(run), resnet=ResNet(), vit=Transformer())


def rebuilt(job):
    """Rebuilt values of a tile against its records, and a list of truth values: whether a sum lies at an edge, for every array, age and case."""
    net, s, b, chips, *more = job
    X, z, seen, edges = HERE[net], dict(np.load(HERE["run"] / "records" / f"{net}_{s}_{b}.npz")), Seen(), []
    if s == "dev":
        for d in chips:
            v, e = levels(X, net, b, d)
            seen.add(f"B {net}, development arrays: levels at t0", v, z["level"][d], EXACT, e)
            edges.append(e)
        for d in more[0]:
            v, e = new_array(X, net, b, d)
            seen.add(f"B {net}, new development arrays: values of the row reads", v, z["values"][d], SINGLE, e[:, None, None])
            edges += e.tolist()
        return seen, edges
    for d in chips:
        v, e = evaluation(X, net, b, d, more[0][:, d], more[1])
        for j, name in enumerate(VALUES):
            seen.add(f"B {net}: value `{name}` of the row reads", v["values"][..., j], z["values"][:, d, ..., j], SINGLE, e[0][:, :, None])
        for name, what in (("level", "level of the group of the site"), ("level_any", "largest level")):
            seen.add(f"B {net}: {what}", v[name], z[name][:, d], SINGLE, e[0][:, :, None])
        if net == "vit":
            seen.counts(f"B {net}: reported windows of the band, fault after and before the renewal", v["windows"], z["windows"][:, d], e[1][:, :, None])
        edges += e.any(axis=0).ravel().tolist()
    return seen, edges


def joined(parts):
    """The counts of several tiles in one."""
    out = Seen()
    for p, _ in parts:
        for k, (n, bad, soft, most, tol) in p.n.items():
            v = out.n.setdefault(k, [0, 0, 0, 0.0, tol])
            v[0], v[1], v[2], v[3] = v[0] + n, v[1] + bad, v[2] + soft, max(v[3], most)
    return out


# ---- D ----
def found(z, i, a, lim, tol):
    """Share of the chips of a tile on which an array is found at the i-th age with the converter model a, (raised, as it is, lowered) x (compared, value) x case x
    replicate. lim: the four limits of the row reads x replicate; tol: tolerance per replicate."""
    v, u = z["values"][i, :, :, a].astype(float), z["level"][i, :, :, a].astype(float)
    u[:, 0] = z["level_any"][i, :, 0, a]                                     # without a fault any group
    out = []
    for near in NEAR:
        hit, far = v[..., None] > lim * (1 + near), u[..., None] > tol * (1 + near)
        rows = hit.any(axis=2)
        out.append(np.concatenate([[x.mean(axis=0) for x in (rows, far, rows | far)], np.moveaxis(hit.mean(axis=0), 1, 0)]))
    return np.array(out)


def with_nine(v):
    """v: .. x case x replicate, with the mean over the nine faults of a column as one more case at the end."""
    return np.concatenate([v, v[..., [CASES.index(f) for f in NINE], :].mean(axis=-2, keepdims=True)], axis=-2)


def tabled(log, run, name, key, val, cols):
    """A table with its intervals: every row once, every value. val: row: (raised, as it is, lowered) x (estimate, ends of the interval)."""
    R = table(run / f"{name}.csv")
    rows_once(log, f"D {name}.csv: every row once", [key(x) for x in R], val)
    R = [x for x in R if key(x) in val]
    between(log, f"D {name}.csv with its intervals", np.moveaxis(np.array([val[key(x)] for x in R]), 1, 0), [[float(x[c]) for c in cols] for x in R])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--chips", type=int, default=4, help="chips of every tile rebuilt in B (every one in a smoke run)")
    ap.add_argument("--workers", type=int, default=2)
    a_, log = ap.parse_args(), Log()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e17_20"], P["smoke"]
    B, lvl, prim = e["n_boot"], e["level"], T.index(ALWAYS["t_primary"])
    # A
    want = ALWAYS | ({} if smoke else FULL)
    there = {"faults": FAULTS, "rows": ROW_FAULTS, "nine": NINE, "arms": ARMS, "values": VALUES, "compared": COMPARED, "when": WHEN, "zero_reads": ZERO_READS, "share": SHARE, "corr": CORR, "runs": list(RUNS.values())}
    log.item("A plan: seed, ages, shares, claims, replicates; faults, converter models, values, compared, zero reads, share of the band, correlation, runs", len(want) + len(there),
             sum(e[k] != v for k, v in want.items()) + sum((sorted(P[k]) != sorted(v)) if k in ("rows", "nine", "runs") else P[k] != v for k, v in there.items()))
    h = cfg["input_sha256"]
    bad = [k for k, v in h.items() if not same_version(REPO, k, v)]
    late = [k for k in bad if smoke and k in OPEN]
    log.item("A hashed inputs of the run equal the files or a version of them in the history", len(h), len(bad) - len(late), None, f"{len(late)} written after the smoke run" if late else "")
    nets = {"resnet": ResNet(), "vit": Transformer()}
    Z = {(n, s, b): dict(np.load(run / "records" / f"{n}_{s}_{b}.npz")) for n in nets for s in ("dev", "use") for b in sorted(int(p.stem.split("_")[2]) for p in (run / "records").glob(f"{n}_{s}_*.npz"))}
    tiles = {n: [b for m, s, b in Z if m == n and s == "use"] for n in nets}
    log.item("A records: tiles", 4, sum([b for m, s, b in Z if m == n and s == "dev"] != list(range(len(X.bl[0]))) for n, X in nets.items()) + (0 if smoke else sum(tiles[n] != list(range(len(X.bl[1]))) for n, X in nets.items())))
    nc = {n: Z[n, "use", tiles[n][0]]["values"].shape[1] for n in nets}
    groups = lambda n, s, b: nets[n].bl[s][b][3] // M if n == "resnet" else c18.K  # noqa: E731
    bad, more = 0, set()
    for (n, s, b), z in Z.items():
        lead = (len(T), nc[n], len(CASES))
        shape = {"level": (nets[n].chips[0], groups(n, 0, b), len(ARMS)), "values": (e["dev_draws"], len(T), len(ARMS), 4)} if s == "dev" else \
            {"values": (*lead, len(ARMS), 4), "level": (*lead, len(ARMS)), "level_any": (*lead, len(ARMS)), "group": (nc[n],)} | ({"windows": (*lead, 2)} if n == "vit" else {})
        bad += sum(k not in z or z[k].shape != v or not np.isfinite(z[k]).all() for k, v in shape.items()) + (s == "use" and int(z.get("n_windows", WINDOWS)) != WINDOWS)
        more |= set(z) - set(shape)
    log.item("A records: names, shapes, finite values", len(Z), int(bad), None, f"not in the protocol: {', '.join(sorted(more))}" if more else "")
    bad = [int(g) != site(X.seed, b, d + (8 if n == "resnet" else 0), ROWS, groups(n, 1, b))["g"] for n, X in nets.items() for b in tiles[n] for d, g in enumerate(Z[n, "use", b]["group"])]
    log.item("A group with the fault of every array", len(bad), sum(bad))
    if not smoke:
        log.item("A chips", 2, int(nc != CHIPS))
    # B
    jobs, lim = [], {}
    V = nets["vit"]
    kind, cal = V.sample(SEED, 2)[0], V.cal()
    for k in dict.fromkeys(kind[0]):                                         # limits `quarter` of the band on all healthy windows of t0
        on = np.nonzero(np.array(kind[0]) == k)[0]
        lim[k] = [float(top(np.concatenate([cal[b][..., j].ravel() for b in on]), np.repeat(on, [cal[b][..., j].size for b in on]), np.ones((1, len(cal)), int), SHARE)[0]) for j in (0, 1)]
    rho = {b: V.R.record(1, b)["rho"][c18.PROBE] for b in tiles["vit"]}
    for n, X in nets.items():
        N, D = nc[n] if smoke else min(a_.chips, nc[n]), e["dev_draws"]
        jobs += [(n, "use", b, sorted({(m + j * nc[n] // N) % nc[n] for j in range(N)}), *((rho[b], lim[kind[1][b]]) if n == "vit" else (np.ones((len(T), nc[n])), None))) for m, b in enumerate(tiles[n])]
        jobs += [(n, "dev", b, range(X.chips[0]), sorted({(b + j * D // NEW_ARRAYS) % D for j in range(NEW_ARRAYS)})) for b in range(len(X.bl[0]))]
    with Pool(a_.workers, start, (str(run),)) as pool:
        parts = pool.map(rebuilt, jobs, chunksize=1)
    joined(parts).report(log)
    edges = [v for _, e_ in parts for v in e_]
    log.item("B arrays by age and case: a sum at the edge between two codes does not count as a difference", len(edges), 0, None, f"{sum(edges)} have one")
    # C
    seen, on13 = Seen(), [CASES.index(f) for f in THIRTEEN]
    for n in nets:
        for b in tiles[n]:
            z, chip = Z[n, "use", b], np.arange(nc[n])
            with np.load(REPO / RUNS["E17.18"] / "records" / f"{n}_use_{b}.npz") as o:
                L, F, g = o["level"][2, :, :nc[n], 1], o["level_f"][3, :, :nc[n], 1, :len(THIRTEEN)], z["group"]      # form law, 32 test inferences
            seen.add(f"C {n}: levels without a fault, ideal converters, against E17.18", np.stack([L[:, chip, g], L.max(axis=-1)]), np.stack([z["level"][:, :, 0, 0], z["level_any"][:, :, 0, 0]]), SINGLE)
            seen.add(f"C {n}: levels with the 13 faults of E17.18, ideal converters", np.stack([F[:, chip, :, g].swapaxes(0, 1), F.max(axis=-1)]), np.stack([z["level"][:, :, on13, 0], z["level_any"][:, :, on13, 0]]), SINGLE)
    row5 = json.loads((REPO / E185 / "config.json").read_text(encoding="utf-8"))["plan"]["faults"]
    for b in tiles["vit"]:
        z, q, w = Z["vit", "use", b]["windows"], lim[kind[1][b]], rho[b]
        old, c = V.R.record(1, b), min(nc["vit"], 6)
        with np.load(REPO / RUNS["E17.15"] / "records" / f"vit_use_{b}.npz") as o, np.load(REPO / E185 / "records" / f"tile_{b}.npz") as r:
            g = Z["vit", "use", b]["group"]
            sums = {"without a fault, against E18": (old["healthy"][c18.PROBE][:, np.arange(nc["vit"]), :, g].transpose(1, 0, 2, 3)[:, :, :, None], z[:, :, :1, 0]),
                    "13 faults after the renewal, against E18": (old["faulty"][c18.PROBE][:, :nc["vit"]], z[:, :, on13, 0]),
                    "13 faults before the renewal, against E17.15": (o["before"][:, :nc["vit"]], z[:, :, on13, 1]),
                    "faults of a row after the renewal, chips 0 to 5, against E18.5": (np.stack([r["sums"][0][:, d, 1:1 + len(row5), :, g[d]] for d in range(c)]).transpose(1, 0, 3, 2, 4),
                                                                                       z[:, :c][:, :, [CASES.index(f) for f in row5], 0])}
        for what, (s, rec) in sums.items():                                  # age x chip x window x case x (running sum, squares)
            k = w[:, :s.shape[1], None, None]
            seen.counts(f"C vit: reported windows of the band, {what}", np.array([((s[..., 0] / k > q[0] * (1 + near)) | (s[..., 1] / k ** 2 > q[1] * (1 + near))).sum(axis=2) for near in NEAR]), rec)
    seen.report(log)
    # D
    limits, healthy, reads, band, keep = {}, {}, {}, {}, {}
    for n_, (n, X) in enumerate(nets.items()):
        stage, weight, _ = X.sample(SEED, 2)
        on = tiles[n]
        sd, su, tw = np.array(stage[0]), np.array(stage[1])[on], np.asarray(weight, float)[on]
        Wd, Wu = [draws(list(q), B, SEED, 11, n_, j) for j, q in enumerate((sd, su))]
        Wt = Wu * tw
        total = Wt.sum(axis=1)
        for a, (arm, _, number) in enumerate(ARMS):
            tol = {}
            for s in dict.fromkeys(sd):
                at = np.nonzero(sd == s)[0]
                v = [Z[n, "dev", b]["level"][..., a].ravel() for b in at]
                tol[s] = top(np.concatenate(v), np.repeat(at, [x.size for x in v]), Wd, e["alpha_check"]), sum(x.size for x in v)
            for i, t in enumerate(T):
                L = {}
                for s in tol:
                    at = np.nonzero(sd == s)[0]
                    v = np.concatenate([Z[n, "dev", b]["values"][:, i, a, :3] for b in at]).astype(float)
                    L[s] = np.array([top(v[:, j], np.repeat(at, e["dev_draws"]), Wd, e["alpha_rows"] / 3) for j in range(3)] + [np.full(B + 1, e["zero_limit"])])
                    limits[n, arm, number, s, t] = [len(v), *L[s][:, 0], tol[s][1], tol[s][0][0]]
                H = 0.0
                for m, b in enumerate(on):
                    H = H + found(Z[n, "use", b], i, a, L[su[m]], tol[su[m]][0]) * Wt[:, m]
                H = with_nine(H / total)
                for j, what in enumerate(COMPARED + VALUES):
                    healthy[n, arm, number, t, what] = ends(H[:, j, 0], lvl)
                    reads |= {(n, arm, number, t, what, f): ends(H[:, j, c], lvl) for c, f in enumerate([*CASES, "nine"]) if c}
                    if i == prim:
                        keep |= {(n, arm, number, what, f): H[:, j, c] for c, f in enumerate([*CASES, "nine"]) if f in ("data_device_stuck", "nine")}
        if n == "vit":
            v = with_nine(sum((Z[n, "use", b]["windows"].mean(axis=1) / WINDOWS).swapaxes(1, 2)[..., None] * Wt[:, m] for m, b in enumerate(on)) / total)   # age x when x case x replicate
            band = {(n, when, t, f or "none"): three(ends(v[i, j, c], lvl)) for i, t in enumerate(T) for j, when in enumerate(WHEN) for c, f in enumerate([*CASES, "nine"])}
    where = lambda x: (x["network"], x["converters"], int(x["reads_per_row"]))  # noqa: E731
    R, key = table(run / "limits.csv"), lambda x: (*where(x), x["part"], float(x["t_rel"]))  # noqa: E731
    rows_once(log, "D limits.csv: every row once", [key(x) for x in R], limits)
    R = [x for x in R if key(x) in limits]
    compare(log, "D limits.csv", [limits[key(x)] for x in R], [[float(x[c]) for c in ("arrays", *VALUES, "groups", "tolerance")] for x in R])
    tabled(log, run, "healthy", lambda x: (*where(x), float(x["t_rel"]), x["compared"]), healthy, ("arrays", "lo", "hi"))
    tabled(log, run, "reads", lambda x: (*where(x), float(x["t_rel"]), x["compared"], x["fault"]), reads, ("arrays", "lo", "hi"))
    tabled(log, run, "band", lambda x: (x["network"], x["fault_present"], float(x["t_rel"]), x["fault"]), band, ("group_windows", "lo", "hi"))
    one = "data_device_stuck"
    est = [keep[n, "noise_1", 16, "rows", one] - keep[n, "noise_1", 1, "rows", one][::-1] for n in nets] + [keep[n, "noise_1", 1, "both", "nine"] - e["found"] for n in nets] \
        + [keep[n, "ideal", 1, "rows", one] - e["found_one"] for n in nets]
    claims(log, run / "primary.csv", {f"P{i + 1}": v for i, v in enumerate(est)}, lvl)
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
