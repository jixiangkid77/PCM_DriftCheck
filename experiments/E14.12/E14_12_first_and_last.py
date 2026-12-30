#!/usr/bin/env python3
"""E14.12: faults in the first and the last matrix of the ResNet-18 and of the transformer: the accuracy they cost, and the share of the harmful ones that the
band, the comparison of the test inferences and, for a row of the first layer, the reads of single rows report.

Run from the project root:

    python experiments/E14.12/E14_12_first_and_last.py              (full run)
    python experiments/E14.12/E14_12_first_and_last.py --smoke      (pipeline check: two chips of each network, few sites, 100 images)
    python experiments/E14.12/E14_12_first_and_last.py --resume results/E14.12/<runstamp>

Needs the runs named in the configuration, data/E14, data/E18 and a C compiler. Outputs per run: results/E14.12/<runstamp>/{config.json, cost.csv, coverage.csv,
healthy.csv, check.csv, rows.csv, cases.csv, primary.csv, partial/*.npz, records/*.npz}, logs/E14.12/E14.12_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import binom  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E14_6_row_reads import gains  # noqa: E402
import E14_7_accuracy_cost as e147  # noqa: E402
from E14_7_config import E147Config  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E17_10_renewal_interval import claims_table  # noqa: E402
from E17_15_config import NUMBERS as NUMBERS_15  # noqa: E402
import E17_15_test_inferences as e1715  # noqa: E402
from E17_16_config import E1716Config  # noqa: E402
import E17_16_partial_tiles as e1716  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E18_1_config import E181Config  # noqa: E402
import E18_1_fault_cost as e181  # noqa: E402
from E18_5_row_faults import broken  # noqa: E402
from E14_12_config import (CHECKSUM, COLUMN, E147_RUN, E148_RUN, E1715_RUN, E1716_RUN, E17_RUN, E181_RUN, HARM, HARMFUL, LAST, MATRICES, NUMBERS, READS, ROW,  # noqa: E402
                           RULES, SHARES, SPANS, E1412Config)

EXP, R, NETS, NC, C18, E16 = "E14.12", 128, ("resnet", "vit"), len(COLUMN), E18Config(), E1716Config()
CORR = {a[0]: a[2] for a in ARMS}[MAIN_ARM]
AGES = C18.t                                             # the read states of a chip are numbered by these four ages, in both networks
_M = []


# ---------------------------------------------------------------------------
# matrices, chips and inputs
# ---------------------------------------------------------------------------

class Matrix:
    """One of the four matrices with its tiles (first row, first column, rows, columns)."""

    def __init__(self, i, D, plan, e):
        self.i, (self.net, self.name, self.width), self.D, self.e, (self.e17c, self.e15, self.e14) = i, MATRICES[i], D, e, plan
        self.n, self.last, self.m, self.dev = NETS.index(self.net), self.name in LAST, self.e14.m, MODELS[self.e14.model]
        rows, cols = D.V[self.name].shape
        self.tiles = [(r, c, min(R, rows - r), min(R, cols - c)) for r in range(0, rows, R) for c in range(0, cols, R)]
        self.of_group = np.concatenate([np.full(-(-t[3] // self.m), b) for b, t in enumerate(self.tiles)])
        self.chips, self.hw = [e.first_chip[self.n] + d for d in range(e.chips)], (1, 1) if self.last else D.hw[self.name]
        a, b = (D.images["use"], D.images["dev"]) if self.net == "resnet" else ((D.images["use_store"], D.images["use"]), (D.images["dev_store"], D.images["dev_use"]))
        self.images = a, (b[0], b[1][:e.n_dev])                                                       # stored images and images in use, of the evaluation and of the development
        self.seed_chip = (self.e17c if self.net == "resnet" else C18).seed_base
        self.n_rows = e.row_sites if i == 0 else 0

    def sites(self, c):
        """Columns with a fault on chip c, tile after tile, each with a row for the checksum device and the polarity of a line that is open."""
        out, e = [], self.e
        for b, (_, _, nr, nc) in enumerate(self.tiles):
            rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 3, self.i, b, c]))
            if (b + c) % e.every[self.i]:
                continue
            cols = np.arange(nc) if self.last else rng.choice(nc, e.sites[self.i], replace=False)
            row, pol = rng.integers(nr, size=len(cols)), rng.integers(2, size=len(cols))
            out += [{"tile": b, "column": int(j), "g": int(j) // self.m, "j1": int(j) % self.m, "i1": int(i), "pol": int(p), "i8": (), "j8": (), "weight": nc * e.every[self.i] / len(cols)} for j, i, p in zip(cols, row, pol)]
        return out

    def rows(self, c):
        """Rows of the first layer with a fault on chip c."""
        return np.random.default_rng(np.random.SeedSequence([self.e.seed_base, 6, c])).choice(self.tiles[0][2], self.n_rows, replace=False)

    def chip(self, s, c):
        """Chip c of the evaluation (s = 1) or of the development (0)."""
        seq = (self.seed_chip, 9, s, c)
        return e17.Chip(self.D, self.dev, seq) if self.net == "resnet" else e18.Chip(self.D, self.dev, seq, self.name)

    def noise(self, chip, role):
        """Read state number role of the matrix on a chip."""
        if self.net == "vit":
            return chip.noise(self.name, role)
        return np.random.default_rng(np.random.SeedSequence([*chip.seq, 1, list(self.D.specs).index(self.name), role])).standard_normal((2,) + self.D.V[self.name].shape)

    def array_seq(self, k, s, c, b, *rest):
        """Seeds of the devices (k = 1) and of the renewals (2) of an array. The first layer has those of E17.16."""
        return np.random.SeedSequence([E16.seed_base, k, 0, b, c, *rest] if self.i == 0 else [self.e.seed_base, k, self.i, s, c, b, *rest])

    def positions(self, k, s, c, plan, n):
        """(image, row, column of the output) of the stored inferences (k = 4) and of those in use (7), the same for every tile. In a classifier, where an
        image is one inference, a run holds images in a random order without a repetition."""
        seq = np.random.SeedSequence([E16.seed_base, k, c, 0] if self.i == 0 else [self.e.seed_base, k, self.i, s, c])
        if self.last and k == 7:
            rng = np.random.default_rng(seq)
            return np.stack([np.concatenate([np.resize(rng.permutation(n), plan[1]) for _ in range(plan[0])])] + [np.zeros(plan[0] * plan[1], int)] * 2, axis=1)
        return e141.runs(seq, 1, plan, n, *self.hw)

    def inputs(self, s, c, run_dir):
        """ti -> stored inputs and inputs in use of every tile, in units of the range (inferences x 128, rows that the matrix does not have at zero)."""
        store, use = self.images[1 - s]
        plan = (self.e15.n_learn + self.e15.n_test, 1), self.e15.eval_runs if s else self.e15.cal_runs
        blocks = [(self.name, *t) for t in self.tiles]
        if not self.last:                                                                            # the images themselves: the same at every age
            out = []
            for k, idx, p in ((4, store, plan[0]), (7, use, plan[1])):
                pos = self.positions(k, s, c, p, len(idx))
                tap = e1716.Tap(SimpleNamespace(net=self.net, D=self.D, tiles=blocks), [pos] * len(blocks))
                for i in range(0, len(idx), self.e.batch):
                    tap.i0, tap.n, x = i, len(idx[i:i + self.e.batch]), self.D.x(idx[i:i + self.e.batch])
                    tap(self.name, x if self.net == "resnet" else patches(x))
                out.append([v.astype(np.float64) for v in tap.X])
            return lambda ti: out
        full = 255.0 if self.net == "resnet" else 127.0

        def of(ti):
            z = np.load(run_dir / "partial" / f"free_{self.net}_{s}_{c}_{ti}.npz")
            got = []
            for k, name, p in ((4, "store", plan[0]), (7, "use", plan[1])):
                v = z[name][self.positions(k, s, c, p, len(z[name]))[:, 0]] / full
                got.append([np.pad(v[:, r:r + nr], ((0, 0), (0, R - nr))) for r, _, nr, _ in self.tiles])
            return got
        return of


def patches(x):
    """The input of the patch embedding, as in E18's network."""
    g = e18.SIDE // e18.PATCH
    return x.reshape(len(x), 3, g, e18.PATCH, g, e18.PATCH).transpose(0, 2, 4, 1, 3, 5).reshape(len(x), g * g, -1)


# ---------------------------------------------------------------------------
# the running networks
# ---------------------------------------------------------------------------

class Net17(e147.Chip):
    """E14.7's ResNet-18, which keeps the input of its classifier."""
    seen = None

    def layer(self, name, x, change=None):
        if name == "linear":
            self.seen = x
        return super().layer(name, x, change)


class Run:
    """A chip of a network in use at the age t, its factors from the renewal at half the age, as in E14.7 and E18.1."""

    def __init__(self, first, last, s, c, t):
        self.first, self.last, self.D, self.net, role = first, last, first.D, first.net, AGES.index(t)
        if self.net == "resnet":
            self.chip = Net17(self.D, first.dev, (first.seed_chip, 9, s, c))
            self.chip.set(t, role)
        else:
            self.chip = e18.Chip(self.D, first.dev, (first.seed_chip, 9, s, c))
            self.chip.at(max(t / 2.0, 1.0), 1 + 2 * role)
            self.gain = self.chip.gains("probe")
            self.chip.at(t, 2 + 2 * role)
            self.change = {n: self.gain[n] * self.D.aq[n] * self.D.scale[n] / (1.0 - self.D.e14.g_min) for n in (first.name, last.name)}

    def x(self, idx):
        return np.ascontiguousarray(self.D.x(idx).transpose(0, 2, 3, 1)) if self.net == "resnet" else self.D.x(idx)

    def scores(self, x):
        """Scores of the classes without a fault; keeps the inputs of the classifier and of the first matrix, and the outputs of the latter."""
        if self.net == "resnet":
            self.out = self.chip.layer("conv1", x)
            y = self.chip.rest(np.maximum(self.out, 0))
            self.at_last, self.at_first = self.chip.seen, x
            return y
        keep = {}

        def lay(name, v):
            keep[name] = v
            return self.chip.product(name, v, self.gain)
        y = e18.run_network(x, self.D.W, lay)
        self.at_last, self.at_first = keep[self.last.name], keep[self.first.name]
        return y

    def with_change(self, x, at, d):
        """Scores of the classes with a change d of the outputs `at` of the first matrix."""
        if self.net == "resnet":
            out = self.out.copy()
            out[..., at] += d
            return self.chip.rest(np.maximum(out, 0))

        def lay(name, v):
            y = self.chip.product(name, v, self.gain)
            if name == self.first.name:
                y[..., at] += d
            return y
        return e18.run_network(x, self.D.W, lay)

    def changes(self, M, site):
        """Per fault of a column the output that it reaches and its change, from the inputs of the last pass without a fault."""
        r, c, nr, nc = M.tiles[site["tile"]]
        v = self.at_last if M.last else self.at_first
        if self.net == "resnet":
            yield from ((at, d[..., 0].reshape(d.shape[:1] if M.last else d.shape[:3])) for _, at, d in ((f, a.start, d) for f, a, d in self.chip.changes(M.name, v, (r, c, nc), site, COLUMN)))
            return
        D, chip, j = self.D, self.chip, c + site["column"]
        q, x = D.q[M.name][r // R, j], np.ascontiguousarray(v[..., r:r + nr].reshape(-1, nr))

        def code(g):
            y = np.empty((len(x), 1), np.float32)
            e18.product(x, D.aq[M.name], np.ascontiguousarray(g[:, None], np.float32), np.full((1, 1), q, np.float32), np.ones(1, np.float32), y)
            return y[:, 0].astype(np.int64)
        old, rows = code(chip.M[M.name][r:r + nr, j]), (slice(r, r + nr), j)
        for f in COLUMN:
            if f == "data_line_open":                                                                # the devices of one polarity no longer count
                k = 1 - site["pol"]
                g, nu = chip.state[M.name][k][rows], chip.state[M.name][2 + k][rows]
                other = M.dev.read(g, M.dev.drifted(g, nu, self.t), self.t, chip.noise(M.name, self.role)[(k, *rows)])
                now = code(-other if site["pol"] == 0 else other)
            else:
                now = e141.stuck_code(old, *map(int, f.split("_")[1:]))
            yield j, ((now - old) * float(q) * self.change[M.name]).astype(np.float32).reshape(v.shape[:1] if M.last else v.shape[:-1])

    def row_changes(self, row):
        """The same for the faults of a row of the first layer of the ResNet-18, whose inputs have a sign: every column."""
        chip, x, n = self.chip, self.at_first, self.first.tiles[0][2]
        G, q = chip.G["conv1"][0], chip.q["conv1"][0]
        code = lambda y: np.clip(np.rint(y / q), -128, 127).astype(np.int32)  # noqa: E731
        y, k = chip.sums("conv1", x, 0, G), np.rint(127.0 * chip.sums("conv1", x, 0, np.eye(n)[:, [row]])).astype(np.int64)
        old = code(y)
        for f in ROW:
            now = code(y + ((broken(k, f) - k) / 127.0).astype(np.float32) * G[row])
            yield slice(None), ((now - old) * q * chip.scale["conv1"]).astype(np.float32)


def lead(z, y):
    """Score of the right class minus the best of the others."""
    right = np.arange(z.shape[-1]) == y[:, None]
    return (z[..., right].reshape(z.shape[:-1]) - np.where(right, -np.inf, z).max(axis=-1)).astype(np.float16)


def seen_images(net, s, e):
    """Images on which the network runs: those in use, and for the evaluation the further ones of E14.7 and E18.1 behind them."""
    M = _M[2 * NETS.index(net)]
    if not s:
        return M.images[1][1]
    more = e147.images(M.D, E147Config(), M.e17c)["further"] if net == "resnet" else e181.further(M.D, E181Config())
    return np.concatenate([M.images[0][1][:e.n_first], more[:e.n_further]])


def make_run(net, s, c, t):
    first, last = _M[2 * NETS.index(net)], _M[2 * NETS.index(net) + 1]
    N = Run(first, last, s, c, t)
    N.t, N.role = t, 2 + 2 * AGES.index(t)
    return N, first, last


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def free_job(net, s, c, ti, e):
    """Inputs of the classifier at the renewal and in use; for the evaluation also the classes without a fault and with every fault of the classifier."""
    t = e.t[ti]
    N, first, last = make_run(net, s, c, t)
    D, role, full, codes = N.D, AGES.index(t), 255.0 if net == "resnet" else 127.0, []
    to_code = lambda v: np.rint(full * D.codes(last.name, v.reshape(len(v), -1))).astype(np.int16)  # noqa: E731
    other = e17.Chip(D, first.dev, (first.seed_chip, 9, s, c)) if net == "resnet" else N.chip
    other.at(max(t / 2.0, 1.0), 1 + 2 * role)
    gain = other.gains("probe")
    for i in range(0, len(first.images[1 - s][0]), e.batch):
        x = D.x(first.images[1 - s][0][i:i + e.batch])
        if net == "resnet":
            other.forward(x, gain, lambda name, v: codes.append(to_code(v)) if name == last.name else None)
        else:
            e18.run_network(x, D.W, lambda name, v: (codes.append(to_code(v)) if name == last.name else None, other.product(name, v, gain))[1])
    if net == "vit":
        other.at(t, N.role)
    out, idx, some = {"store": np.concatenate(codes)}, seen_images(net, s, e), last.sites(c) if s else []
    y, use, ref, pred, front = (D.T["y"] if net == "resnet" else D.y)[idx].astype(np.int16), [], [], [], []
    for i in range(0, len(idx), e.batch):
        z = N.scores(N.x(idx[i:i + e.batch]))
        use.append(to_code(N.at_last))
        ref.append(z.argmax(axis=1))
        front.append(lead(z, y[i:i + e.batch]))
        p = np.empty((len(some) * NC, len(z)), np.uint8)
        for k, site in enumerate(some):
            for f, (at, d) in enumerate(N.changes(last, site)):
                u = z.copy()
                u[:, at] += d
                p[k * NC + f] = u.argmax(axis=1)
        pred.append(p)
    out.update(use=np.concatenate(use), ref=np.concatenate(ref).astype(np.int16), ref_lead=np.concatenate(front), label=y)
    return {**out, "pred": np.concatenate(pred, axis=1)} if s else out


def loss_job(net, look, c, k, cases, e):
    """Classes given to a part of the images with every fault of the list in the first matrix, one at a time, each as a whole pass."""
    N, first, _ = make_run(net, 1, c, e.t_loss)
    a, n, size = (0, e.n_first, e.batch * e.batches) if look == "use" else (e.n_first, e.n_further, e.batch * e.batches)
    idx = seen_images(net, 1, e)[a:a + n][k * size:(k + 1) * size]
    out = [loss_batch(N, first, idx[i:i + e.batch], c, cases) for i in range(0, len(idx), e.batch)]
    return {"cases": np.array(cases, np.int32), **{q: np.concatenate([o[q] for o in out], axis=-1) for q in out[0]}}


def loss_batch(N, first, idx, c, cases):
    x, y, some, rows = N.x(idx), (N.D.T["y"] if N.net == "resnet" else N.D.y)[idx], first.sites(c), first.rows(c)
    z = N.scores(x)
    pred, front, at = np.empty((len(cases), len(x)), np.int16), np.empty((len(cases), len(x)), np.float16), {q: i for i, q in enumerate(cases)}
    for s in range(len(some) + len(rows)):
        own, of = s < len(some), lambda f: s * NC + f if s < len(some) else len(some) * NC + (s - len(some)) * len(ROW) + f  # noqa: B023
        if any(of(f) in at for f in range(NC if own else len(ROW))):
            for f, (j, d) in enumerate(N.changes(first, some[s]) if own else N.row_changes(int(rows[s - len(some)]))):
                if of(f) in at:
                    u = N.with_change(x, j, d)
                    pred[at[of(f)]], front[at[of(f)]] = u.argmax(axis=1), lead(u, y)
    return {"ref": z.argmax(axis=1).astype(np.int16), "ref_lead": lead(z, y), "pred": pred, "pred_lead": front, "label": y.astype(np.int16)}


class Tile(e18.Array):
    """A tile of one of the matrices with its checksum columns. Rows that the matrix does not have are empty and get no input; the last group is filled with
    empty columns (value zero), which are converted and added like the others. Step of the converters and probe are those of the network. With a chip the
    data devices and their read states are those of the chip, else all are the array's own."""

    def __init__(self, M, b, seq, chip=None):
        r, c, self.nr, self.nc = M.tiles[b]
        self.net, self.part, self.W = M.net, (slice(r, r + self.nr), slice(c, c + self.nc)), np.zeros((R, -(-self.nc // M.m) * M.m))
        self.W[:self.nr, :self.nc] = M.D.V[M.name][self.part]
        e17.Array.__init__(self, self.W, np.ones((1, R)), M.dev, M.e15, M.e14, E9Config(), seq)
        self.q, self.p = float(M.D.q[M.name][r // R, c]), np.r_[M.D.probe[M.name][self.part[0]], np.zeros(R - self.nr)]
        for k, v in zip(("gp", "gn", "nup", "nun"), chip.state[M.name] if chip else ()):
            self.arr[k][:self.nr, :self.nc] = v[self.part]

    def state(self, noise):
        self.given = None if noise is None else noise[(slice(None),) + self.part]

    def read(self, t):
        a, dev, n = self.arr, self.dev, self.rng.standard_normal((2,) + self.arr["gp"].shape)
        if self.first is not None:                                                                   # the test inferences, right after the probe
            n = self.corr * self.first + math.sqrt(1.0 - self.corr ** 2) * n
        elif self.given is not None:
            n[:, :self.nr, :self.nc] = self.given
        S = {"Rp": dev.read(a["gp"], dev.drifted(a["gp"], a["nup"], t), t, n[0]), "Rn": dev.read(a["gn"], dev.drifted(a["gn"], a["nun"], t), t, n[1]), "Gp": 0.0, "Gn": 0.0, "vp": 0.0, "vn": 0.0}
        if self.renewing:
            self.states, self.first = [S] if self.first is None else self.states + [S], n
        return S

    def factor(self, X):
        return X.sum(axis=1) / self.p.sum() if self.net == "resnet" else e18.factor(X, self.p, 0)

    def statistics(self, X, c, s, k, g):
        """The residual with the centre of the probe and with that at zero."""
        r = c - s
        return np.stack([r - self.factor(X)[:, None] * k["P"][g][None], r])


def with_fault(A, X, S, f, fp, cd, ck, k):
    """Statistics of the group with a fault (centres x inferences x 1)."""
    cg, kg = e1715.group(A, X, S, f, fp, cd, ck)
    return A.statistics(X, kg * (A.q * A.stp), (A.lam * A.q * cg.sum(axis=1))[:, None], k, slice(fp["g"], fp["g"] + 1))


def levels(A, Xt, some):
    """Comparison of the test inferences of a renewal with their products (E17.15). Per number of them and group: largest root mean square error of a column over
    the median of the columns of its kind; the same for the group with every fault of every site, there at the renewal. Empty columns are left out."""
    m, C, K, nc, (Sp, St) = A.m, A.C, A.K, A.nc, A.states
    lsb, W = np.r_[np.full(C, A.q), np.full(K, A.q * A.stp)], A.W * (1.0 - A.g_min)
    exact = Xt @ np.concatenate([W, A.lam * W.reshape(R, K, m).sum(axis=2)], axis=1)
    probe, test = [A.healthy(X, S, False)[2:4] for X, S in ((A.p[None], Sp), (Xt, St))]
    ref, size = np.abs(A.p @ W).sum(), np.abs(probe[0][0] * A.q)
    parts = lambda y, x: np.stack([[(y[:n] ** 2).mean(axis=0), (y[:n] * x[:n]).mean(axis=0), (x[:n] ** 2).mean(axis=0)] for n in NUMBERS])  # noqa: E731   numbers x 3 x columns

    def level(q, kappa):
        e = np.sqrt(np.maximum(kappa ** 2 * q[:, 0] - 2.0 * kappa * q[:, 1] + q[:, 2], 0.0))
        z = np.zeros_like(e)
        z[:, :nc], z[:, C:] = e[:, :nc] / np.median(e[:, :nc], axis=1, keepdims=True), e[:, C:] / np.median(e[:, C:], axis=1, keepdims=True)
        return np.maximum(z[:, :C].reshape(len(e), K, m).max(axis=2), z[:, C:])
    q = parts(np.concatenate(test, axis=1) * lsb, exact)
    healthy, F = level(q, ref / size.sum()), np.zeros((len(NUMBERS), len(some), len(COLUMN + CHECKSUM)))
    for i, fp in enumerate(some):
        g, cols = fp["g"], np.r_[fp["g"] * m:(fp["g"] + 1) * m, C + fp["g"]]
        for fi, f in enumerate(COLUMN + CHECKSUM):
            c0, c1, v = e1715.group(A, A.p[None], Sp, f, fp, *probe), e1715.group(A, Xt, St, f, fp, *test), q.copy()
            v[:, :, cols] = parts(np.concatenate(c1, axis=1) * lsb[cols], exact[:, cols])
            F[:, i, fi] = level(v, ref / (size.sum() - size[cols[:m]].sum() + np.abs(c0[0][0] * A.q).sum()))[:, g]
    return healthy, F


def row_values(A, S, f, row):
    """E18.5's value of the row reads for the rows that the matrix has: largest deviation of the gain of a row, with every row alone at the largest input and
    at the smallest."""
    def outputs(c):
        c = c.copy()
        if f is not None:
            c[:, row] = broken(c[:, row], f)
        return A.convert(c / 127.0, S, False, None)[0] * A.q
    T, E = (A.W * (1.0 - A.g_min)), 127 * np.eye(R, dtype=np.int64)[:A.nr]
    h, T = float(np.abs(A.p @ T).sum()) / max(float(np.abs(outputs(np.rint(127.0 * A.p)[None].astype(np.int64))).sum()), 1e-12), T[:A.nr]
    return [gains(h * outputs(E) - T, T).max(), gains(-h * outputs(-E) - T, T).max()]


def tile_job(i, c, e, run_dir):
    """The tiles of a matrix on chip c at every age: window sums over the width of t0 of every group (centres x groups x windows x 2) and of the group with every
    fault (centres x sites x faults x windows x 2), mean squares, factor of the law, errors of the test inferences; in the first layer the faults of a row."""
    M = _M[i]
    chip, some, w, X = M.chip(1, c), M.sites(c), M.e15.window, M.inputs(1, c, run_dir)
    nw, G, S_, FS = math.prod(M.e15.eval_runs) // w, len(M.of_group), len(some), COLUMN + CHECKSUM
    out, first = {}, {}
    for ti, t in enumerate(e.t):
        role, (Xs, Xu) = AGES.index(t), X(ti)
        chip.at(t, 2 + 2 * role)
        r = {"healthy": np.zeros((2, G, nw, 2), np.float32), "faulty": np.zeros((2, S_, len(FS), nw, 2), np.float32), "ms": np.zeros((2, G)), "law": np.zeros(len(M.tiles)), "level": np.zeros((len(NUMBERS), G)),
             "level_f": np.zeros((len(NUMBERS), S_, len(FS))), "codes": np.zeros(2, np.int64)}
        for b in range(len(M.tiles)):
            on, mine, xs, x = M.of_group == b, [j for j, v in enumerate(some) if v["tile"] == b], Xs[b][M.e15.n_learn:], Xu[b]
            A = Tile(M, b, M.array_seq(1, 1, c, b), chip)
            A.rng = np.random.default_rng(M.array_seq(2, 1, c, b, E16.t.index(t) if i == 0 else ti))
            A.state(M.noise(chip, 1 + 2 * role))
            k = A.renew_timed(max(t / 2.0, 1.0), None, xs, CORR)
            A.state(M.noise(chip, 2 + 2 * role))
            S = A.read(t)
            s0 = first.setdefault(b, band.shrunk(k["all"]))
            y, s, cd, ck, _ = A.healthy(x, S, False)
            u = A.statistics(x, y, s, k, slice(None))
            r["healthy"][:, on] = np.stack([e17.three(v / z, w)[..., :2].transpose(1, 0, 2) for v, z in zip(u, s0)])
            r["ms"][:, on], r["law"][b] = k["all"], M.law[b].variance(Xs[b], ti, True if M.net == "resnet" else 0)
            for j in mine:
                for fi, f in enumerate(FS):
                    v = with_fault(A, x, S, f, some[j], cd, ck, k)
                    r["faulty"][:, j, fi] = np.stack([e17.three(v[o] / s0[o][some[j]["g"]], w)[:, 0, :2] for o in (0, 1)])
            r["level"][:, on], F = levels(A, xs, [some[j] for j in mine])
            r["level_f"][:, mine] = F
            r["codes"] += (cd[:, :A.nc] != np.clip(np.rint((np.float32(x[:, :A.nr]) @ chip.M[M.name][A.part]) / np.float32(A.q)), -128, 127)).sum(), cd[:, :A.nc].size
            if i:
                continue
            rows = M.rows(c)
            r["row"], r["row_windows"], r["reads"] = rows, np.zeros((2, len(rows), len(ROW), G, nw, 2), np.float32), np.zeros((1 + A.nr * len(ROW), 2))
            for a, f in np.ndindex(len(rows), len(ROW)):                                             # as in E18.5
                Z = x.copy()
                Z[:, rows[a]] = broken(np.rint(127.0 * x[:, rows[a]]), ROW[f]) / 127.0
                y, s, *_ = A.healthy(Z, S, False)
                v = A.statistics(x if ROW[f] == "word_line_open" else Z, y, s, k, slice(None))
                r["row_windows"][:, a, f] = np.stack([e17.three(p / z, w)[..., :2].transpose(1, 0, 2) for p, z in zip(v, s0)])
            A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 8, c, ti]))
            A.state(None)
            S = A.read(max(t / 2.0, 1.0))
            r["reads"][:] = [row_values(A, S, None, 0)] + [row_values(A, S, f, a) for a in range(A.nr) for f in ROW]
        out.update({f"{k}_{ti}": v for k, v in r.items()})
    return out


def dev_job(i, c, e, run_dir):
    """Development arrays of a matrix at t0 with the inputs of development chip c: window sums (centres x draws x groups x windows x 2), errors of the test inferences."""
    M, w = _M[i], _M[i].e15.window
    (Xs, Xu), n, nw = M.inputs(0, c, run_dir)(0), e.dev_draws[i], math.prod(M.e15.cal_runs) // w
    H, L = np.zeros((2, n, len(M.of_group), nw, 2), np.float32), np.zeros((len(NUMBERS), n, len(M.of_group)))
    for b, d in np.ndindex(len(M.tiles), n):
        A, on = Tile(M, b, M.array_seq(1, 0, c, b, d)), M.of_group == b
        A.rng = np.random.default_rng(M.array_seq(2, 0, c, b, d))
        k = A.renew_timed(1.0, None, Xs[b][M.e15.n_learn:], CORR)
        y, s, *_ = A.healthy(Xu[b], A.read(1.0), False)
        H[:, d, on] = np.stack([e17.three(v / z, w)[..., :2].transpose(1, 0, 2) for v, z in zip(A.statistics(Xu[b], y, s, k, slice(None)), band.shrunk(k["all"]))])
        L[:, d, on] = levels(A, Xs[b][M.e15.n_learn:], [])[0]
    return {"healthy": H, "level": L}


def read_job(e):
    """Row reads of new arrays of the first layer without a fault (draws x ages x signs)."""
    out = np.zeros((e.read_draws, len(e.t), 2))
    for d in range(e.read_draws):
        A = Tile(_M[0], 0, np.random.SeedSequence([e.seed_base, 9, 0, d]))
        A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 9, 1, d]))
        for ti, t in enumerate(e.t):
            out[d, ti] = row_values(A, A.read(max(t / 2.0, 1.0)), None, 0)
    return {"reads": out}


def worker(arg):
    kind, name, *rest, run_dir = arg
    out = run_dir / ("partial" if kind in ("free", "loss") else "records") / f"{name}.npz"
    if out.exists():
        return name, 0.0
    t0 = time.perf_counter()
    rec = free_job(*rest) if kind == "free" else loss_job(*rest) if kind == "loss" else read_job(*rest) if kind == "reads" else {"tile": tile_job, "dev": dev_job}[kind](*rest, run_dir)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return name, time.perf_counter() - t0


def as_before(c, run_dir):
    """The first layer of chip c at 10^4 t0 on the array of E17.16, with the inputs of this run: largest difference of its healthy windows from the record there."""
    M, S = _M[0], e1716.Side("resnet", _M[0].D, (_M[0].e17c, _M[0].e15, _M[0].e14), E16, None)
    z, old, ti = np.load(ROOT / E1716_RUN / "records" / "design.npz"), np.load(ROOT / E1716_RUN / "records" / f"resnet_{c}_{E16.t.index(1e4)}.npz"), E16.t.index(1e4)
    S.Xd = [z[f"inputs_{b}"].astype(np.float64) for b in range(len(S.tiles))]
    (Xs, Xu), A = M.inputs(1, c, run_dir)(0), S.array(0, c, None)[0]
    A.rng = np.random.default_rng(np.random.SeedSequence([E16.seed_base, 2, 0, 0, c, ti]))
    k = e17.renewal(A, 5e3, Xs[0][:M.e15.n_learn], Xs[0][M.e15.n_learn:], CORR)
    y, s, *_ = A.healthy(Xu[0], A.read(1e4), False)
    o = band.OI[S.o]
    return float(np.abs(e17.three(A.statistics(Xu[0], y, s, k, slice(None))[o] / band.shrunk(k["all"][o]), M.e15.window)[..., :2].astype(np.float32) - old["healthy_0"]).max())


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def losses(M, e, ti, run_dir):
    """Per chip and case (sites x faults of a column, then rows x faults of a row): images lost on balance among those in use and among the further ones, images changed
    among the latter and the number of them that the case ran on. None where the faults of the matrix did not run at this age."""
    if not M.last and e.t[ti] != e.t_loss:
        return None
    n = len(M.sites(M.chips[0])) * NC + M.n_rows * len(ROW)
    out = {k: np.zeros((len(M.chips), n), np.int64) for k in ("use", "lost", "gross", "seen", "seen_use")}
    for d, c in enumerate(M.chips):
        if M.last:
            z = np.load(run_dir / "partial" / f"free_{M.net}_1_{c}_{ti}.npz")
            parts = [(slice(None), a, (z["ref"] == z["label"])[on].astype(int) - (z["pred"][:, on] == z["label"][on])) for a, on in ((True, slice(0, e.n_first)), (False, slice(e.n_first, None)))]
        else:
            parts = []
            for p in sorted((run_dir / "partial").glob(f"loss_{M.net}_*_{c}_*.npz")):
                z = np.load(p)
                parts.append((z["cases"], "_use_" in p.name, (z["ref"] == z["label"]).astype(int) - (z["pred"] == z["label"])))
        for on, first, v in parts:
            for k, x in (("use", v.sum(axis=1)), ("seen_use", v.shape[1])) if first else (("lost", v.sum(axis=1)), ("gross", np.abs(v).sum(axis=1)), ("seen", v.shape[1])):
                out[k][d, on] += x
    return out


def tables(run_dir, e, log):
    rows, V = {k: [] for k in ("cost", "coverage", "healthy", "check", "rows", "cases")}, {}
    W = [e17.resamples(np.zeros(e.chips, int), e.n_boot, [e.seed_base, 11, n, 1]) for n in (0, 1)]                                                              # chips of the evaluation
    Wd = [e17.resamples(np.zeros(e.chips, int), e.n_boot, [e.seed_base, 11, n, 0]) for n in (0, 1)]                                                             # chips of the development
    put = lambda name, v: dict(zip((name, f"{name}_lo", f"{name}_hi"), e17.interval(v[np.isfinite(v)], e.level) if np.isfinite(v[0]) and np.isfinite(v).mean() > 0.95 else (float(v[0]) if np.isfinite(v[0]) else "", "", "")))  # noqa: E731

    def by_chip(x, w, chip, n):
        """Numerator and denominator of a weighted mean over cases, summed per chip, in every replicate; x: cases, or pairs of limits x cases with the pair of every replicate."""
        one = np.zeros((len(chip), e.chips))
        one[np.arange(len(chip)), chip] = w
        den = W[n] @ one.sum(axis=0)
        return (W[n] @ (x @ one), den) if x.ndim == 1 else ((x @ one), den)
    ratio = lambda a, b: np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)  # noqa: E731

    # limits
    blocks = json.loads((ROOT / E17_RUN / "partial" / "blocks.json").read_text(encoding="utf-8"))["blocks"]["dev"]
    stage = np.array([b[0].split(".")[0] for b in blocks])
    first, ai = np.nonzero(stage == "layer1")[0], [a[0] for a in ARMS].index(MAIN_ARM)
    W1 = e17.resamples(stage, e.n_boot, [e.seed_base, 11, 2])
    L, tol = {}, {}
    for M in _M:
        if M.i == 0:
            cal = [np.load(ROOT / E17_RUN / "records" / f"cal_{b}.npz")["cal"][ai] for b in first]
            x = [np.concatenate([v[e17.NAMES.index(o)][..., :2].reshape(-1, 2) for v in cal]) for o in ("p1_shrunk", "none_shrunk")]
            own, w = np.concatenate([np.full(v[0][..., 0].size, b) for v, b in zip(cal, first)]), W1
            err = [np.load(ROOT / E1715_RUN / "records" / f"resnet_dev_{b}.npz")["level"][0] for b in first]                                                   # chips x numbers x groups
            lev, own_l = [np.concatenate([v[:, NUMBERS_15.index(n)].ravel() for v in err]) for n in NUMBERS], np.concatenate([np.full(v[:, 0].size, b) for v, b in zip(err, first)])
        else:
            Z = [np.load(run_dir / "records" / f"dev_{M.i}_{c}.npz") for c in range(e.chips)]
            x, w = [np.concatenate([z["healthy"][o].reshape(-1, 2) for z in Z]) for o in (0, 1)], Wd[M.n]
            own, own_l = [np.concatenate([np.full(z[k][0, ..., 0, 0].size * m if k == "healthy" else z[k][0].size, d) for d, z in enumerate(Z)]) for k, m in (("healthy", Z[0]["healthy"].shape[3]), ("level", 1))]
            lev = [np.concatenate([z["level"][q].ravel() for z in Z]) for q in range(len(NUMBERS))]
        for o, s in np.ndindex(2, len(SHARES)):
            L[M.i, o, tuple(SHARES)[s]] = np.stack([e17.weighted_quantile(x[o][:, q], own, w, 1.0 - tuple(SHARES.values())[s]) for q in (0, 1)], axis=1)
        for q, n in enumerate(NUMBERS):
            tol[M.i, n] = e17.weighted_quantile(lev[q], own_l, w, 1.0 - e.alpha_check)
        log.info("limits of %s: %d windows and %d groups of the development, probe, quarter: %.3f and %.3f, tolerance %.2f", M.name, len(own), len(own_l), *L[M.i, 0, "quarter"][0], tol[M.i, NUMBERS[0]][0])

    def reported(x, lim, w_, chip, n, sets):
        """x: cases x windows x 2. Per length and set of cases the numerator and the denominator of the share reported in every replicate, and the shares of the sample."""
        u, back = np.unique(lim.astype(np.float32), axis=0, return_inverse=True)
        back, one = back.ravel(), {s: by_chip(np.zeros((1, len(chip))), w_ * m, chip, n)[1] for s, m in sets.items()}
        A, own = {(g, s): np.empty((len(u), e.chips)) for g in SPANS for s in sets}, {}
        D = {s: np.zeros((len(chip), e.chips)) for s in sets}
        for s, m in sets.items():
            D[s][np.arange(len(chip)), chip] = w_ * m
        for i, (a, b) in enumerate(u):
            h = (x[..., 0] > a) | (x[..., 1] > b)
            for g in SPANS:
                v = h.reshape(len(x), -1, g).any(axis=2).mean(axis=1)
                if i == back[0]:
                    own[g] = v
                for s in sets:
                    A[g, s][i] = v @ D[s]
        return {k: ((W[n] * v[back]).sum(axis=1), one[k[1]]) for k, v in A.items()}, own

    for ti, t in enumerate(e.t):
        for n, net in enumerate(NETS):
            both, rate, count = {}, {}, {}
            for M in (_M[2 * n], _M[2 * n + 1]):
                Z = [np.load(run_dir / "records" / f"tile_{M.i}_{c}.npz") for c in M.chips]
                key, some, S_ = {"network": net, "matrix": M.name, "t_rel": t}, [M.sites(c) for c in M.chips], len(M.sites(M.chips[0]))
                site_w, group = np.array([[v["weight"] for v in s] for s in some]), np.array([[M.of_group.tolist().index(v["tile"]) + v["g"] for v in s] for s in some])
                Q = losses(M, e, ti, run_dir)
                nf, chip = len(COLUMN + CHECKSUM), np.repeat(np.arange(e.chips), S_ * len(COLUMN + CHECKSUM))
                fault, w_ = np.tile(np.arange(nf), e.chips * S_), np.repeat(site_w.ravel(), nf)
                sets = {"every fault": fault < NC, **{f: fault == NC + i for i, f in enumerate(CHECKSUM)}}
                loss = np.zeros(len(fault))
                if Q:
                    full = lambda v: np.concatenate([v[:, :S_ * NC].reshape(e.chips, S_, NC), np.zeros((e.chips, S_, len(CHECKSUM)), v.dtype)], axis=2).ravel()  # noqa: E731
                    lost, seen = full(Q["lost"]), full(Q["seen"])
                    loss = lost / e.n_further
                    for h in HARM:
                        sets[f"above {100 * h:g} point{'s' if h > 0.01 else ''}"] = (seen == e.n_further) & (lost > round(h * e.n_further))
                    # cost
                    cases = [(f, fault == i) for i, f in enumerate(COLUMN)] + [("nine", fault < NC)]
                    use, gross = full(Q["use"]), full(Q["gross"])
                    assert (full(Q["seen_use"])[fault < NC] == e.n_first).all()
                    for f, on in cases:
                        bad, a = {h: on & (seen == e.n_further) & (lost > round(h * e.n_further)) for h in HARM}, on & (seen == e.n_further)
                        rows["cost"].append({**key, "fault": f, "cases": int(on.sum()), **put("mean_loss", ratio(*by_chip(100.0 * use / e.n_first, w_ * on, chip, n))), "on_further_images": int(a.sum()),
                                             **{f"above_{100 * h:g}": int(m.sum()) for h, m in bad.items()}, "above_1_by_chance": float(binom.sf((gross[a] + round(HARMFUL * e.n_further)) // 2, gross[a], 0.5).sum()),
                                             **put("share_above_1", ratio(*by_chip(1.0 * bad[HARMFUL], w_ * on, chip, n))), "largest_loss": float(100.0 * loss[a].max(initial=0.0))})
                harm = f"above {100 * HARMFUL:g} point"
                # windows over the width in use
                case = {}
                for rule, centre, width in RULES:
                    o, tile = ("probe", "zero").index(centre), M.of_group
                    v = np.ones((e.chips, len(tile)))
                    if width != "t0":
                        for d, z in enumerate(Z):
                            for b in range(len(M.tiles)):
                                g = tile == b
                                v[d, g] = e177.inverse(width, z[f"ms_{ti}"][o, g][None], z["ms_0"][o, g][None], np.sqrt(z[f"law_{ti}"][[b]] / z["law_0"][[b]]))[0]
                    k = np.stack([v, v * v], axis=-1).astype(np.float32)
                    H = np.stack([z[f"healthy_{ti}"][o] for z in Z]) * k[:, :, None]
                    F = np.stack([z[f"faulty_{ti}"][o] for z in Z]) * np.take_along_axis(k, group[..., None], axis=1)[:, :, None, None]
                    for s in SHARES:
                        got, _ = reported(H.reshape(-1, *H.shape[2:]), L[M.i, o, s], np.ones(H.shape[0] * H.shape[1]), np.repeat(np.arange(e.chips), H.shape[1]), n, {"healthy": 1.0})
                        for g in SPANS:
                            rate[M.i, rule, s, g] = q = ratio(*got[g, "healthy"])
                            rows["healthy"].append({**key, "rule": rule, "limits": s, "inferences": 100 * g, **put("reported", q)})
                        got, own = reported(F.reshape(-1, *F.shape[3:]), L[M.i, o, s], w_, chip, n, sets)
                        for (g, name), q in got.items():
                            both[M.i, rule, s, g, name], on = q, sets[name]
                            count[M.i, name] = int(on.sum())
                            part = (loss * w_)[on] if name.startswith("above") else np.zeros(1)
                            rows["coverage"].append({**key, "rule": rule, "limits": s, "inferences": 100 * g, "faults": name, "cases": int(on.sum()), **put("reported", ratio(*q)), "undefined": int((q[1][1:] == 0).sum()),
                                                     "loss_reported": float((own[g][on] * part).sum() / part.sum()) if part.sum() > 0 else "", "every_time": int((own[g][on] == 1).sum()), "less_than_half": int((own[g][on] < 0.5).sum())})
                            case[rule, s, g] = own[g].reshape(e.chips, S_, nf)
                    if M.i == 0:                                                                     # faults of a row: any group of the tile
                        B = np.stack([z[f"row_windows_{ti}"][o] for z in Z]) * k[:, None, None, :, None]                                                         # chips x rows x faults x groups x windows x 2
                        for s in SHARES:
                            a, b = L[0, o, s][0].astype(np.float32)
                            h = ((B[..., 0] > a) | (B[..., 1] > b)).any(axis=3)
                            V["row", rule, s, ti] = h.reshape(*h.shape[:3], -1, 10).any(axis=-1).mean(axis=(0, 1, 3))
                            h = ((H[..., 0] > a) | (H[..., 1] > b)).any(axis=1)
                            V["row", rule, s, ti, "none"] = h.reshape(len(h), -1, 10).any(axis=-1).mean()
                # test inferences
                for q, number in enumerate(NUMBERS):
                    above = lambda x: (x.ravel()[None] > tol[M.i, number][:, None]).astype(np.float32)  # noqa: E731,B023
                    lv, lf = np.stack([z[f"level_{ti}"][q] for z in Z]), np.stack([z[f"level_f_{ti}"][q] for z in Z])
                    for name, x, w__, ch in [("healthy", lv, np.ones(lv.size), np.repeat(np.arange(e.chips), lv.shape[1]))] + [(f, lf, w_ * (fault == i), chip) for i, f in enumerate(COLUMN + CHECKSUM)] \
                            + [("nine", lf, w_ * (fault < NC), chip)] + ([("harmful", lf, w_ * sets[harm], chip)] if Q else []):
                        a, b = by_chip(above(x), w__, ch, n)
                        V["check", M.i, number, ti, name] = ratio((W[n] * a).sum(axis=1), b)
                        rows["check"].append({**key, "inferences": number, "groups": name, "cases": int((w__ > 0).sum()), **put("failed", V["check", M.i, number, ti, name])})
                if Q and t == e.t_loss:
                    use = Q["use"][:, :S_ * NC].reshape(e.chips, S_, NC)
                    lo, se, gr = [Q[k][:, :S_ * NC].reshape(e.chips, S_, NC) for k in ("lost", "seen", "gross")]
                    for d, j, f in np.ndindex(e.chips, S_, NC):
                        v, r = some[d][j], M.tiles[some[d][j]["tile"]]
                        rows["cases"].append({"network": net, "matrix": M.name, "chip": M.chips[d], "first_row": r[0], "column": r[1] + v["column"], "fault": COLUMN[f], "polarity": v["pol"], "weight": v["weight"], "lost_in_use": int(use[d, j, f]), "further_images": int(se[d, j, f]),
                                              "lost_further": int(lo[d, j, f]) if se[d, j, f] else "", "changed_further": int(gr[d, j, f]) if se[d, j, f] else "", **{f"{r_}_quarter_{100 * g}": round(float(case[r_, "quarter", g][d, j, f]), 4) for r_, _, _ in RULES for g in SPANS}})
            # both matrices of the network, each with the width recommended for it
            wide = {M.i: M.width for M in _M[2 * n:2 * n + 2]}
            for s in SHARES:
                for g in SPANS:
                    q = np.maximum(*[rate[i, w_i, s, g] for i, w_i in wide.items()])
                    V["healthy", n, s, g, ti] = q
                    rows["healthy"].append({"network": net, "matrix": "larger of the two", "t_rel": t, "rule": "recommended", "limits": s, "inferences": 100 * g, **put("reported", q)})
                    for name in ["every fault"] + [f"above {100 * h:g} point{'s' if h > 0.01 else ''}" for h in HARM]:
                        for rule in [*(r[0] for r in RULES), "recommended"]:
                            got = [both.get((i, w_i if rule == "recommended" else rule, s, g, name)) for i, w_i in wide.items()]
                            if None not in got:
                                V["share", n, rule, s, g, name, ti] = v = ratio(sum(a for a, _ in got), sum(b for _, b in got))
                                rows["coverage"].append({"network": net, "matrix": "both", "t_rel": t, "rule": rule, "limits": s, "inferences": 100 * g, "faults": name, "cases": sum(count[i, name] for i in wide),
                                                         **put("reported", v), "undefined": int((~np.isfinite(v[1:])).sum()), "loss_reported": "", "every_time": "", "less_than_half": ""})
            log.info("tables: %s, %g t0", net, t)
        # faults of a row of the first layer
        M, S_, dev = _M[0], len(_M[0].sites(_M[0].chips[0])), np.load(run_dir / "records" / "reads.npz")["reads"][:, ti]
        lim = {"positive": np.array([np.quantile(dev[:, 0], 1.0 - e.alpha_reads, method="inverted_cdf"), np.inf]), "both": np.quantile(dev, 1.0 - e.alpha_reads / 2.0, axis=0, method="inverted_cdf")}
        X, Q = np.stack([np.load(run_dir / "records" / f"tile_0_{c}.npz")[f"reads_{ti}"] for c in M.chips]), losses(M, e, ti, run_dir)
        found = {r: (X > lim[r]).any(axis=2) for r in READS}                                         # chips x (no fault, rows x faults)
        for f, name in enumerate(("none",) + ROW):
            on = [0] if f == 0 else [1 + a * len(ROW) + f - 1 for a in range(M.tiles[0][2])]
            row = {"t_rel": t, "fault": name, "rows_read": len(on) * e.chips if f else 0}
            for r in READS:
                V["reads", name, r, ti] = (W[0] @ found[r][:, on].mean(axis=1)) / W[0].sum(axis=1)
                row.update(put(f"found_{r}", V["reads", name, r, ti]))
            row.update({f"runs_of_1000_{r}_{s}": float(V["row", r, s, ti, "none"] if f == 0 else V["row", r, s, ti][f - 1]) for r in ("law", "median", "constant") for s in SHARES})
            if Q and f:
                at = [S_ * NC + a * len(ROW) + f - 1 for a in range(M.n_rows)]
                use, lost, seen = Q["use"][:, at], Q["lost"][:, at], Q["seen"][:, at] == e.n_further
                row.update({"cases": use.size, **put("mean_loss", (W[0] @ (100.0 * use / e.n_first).mean(axis=1)) / W[0].sum(axis=1)), "on_further_images": int(seen.sum()), **{f"above_{100 * h:g}": int((seen & (lost > round(h * e.n_further))).sum()) for h in HARM},
                            "largest_loss": float(100.0 * lost[seen].max(initial=0) / e.n_further)})
            else:
                row.update({k: "" for k in ("cases", "mean_loss", "mean_loss_lo", "mean_loss_hi", "on_further_images", *(f"above_{100 * h:g}" for h in HARM), "largest_loss")})
            rows["rows"].append(row)
    tp, title = e.t.index(e.t_loss), ("ResNet-18", "transformer")
    claims = [(f"{title[n]}: harmful faults of both matrices reported within 1000 inferences (recommended width, limits quarter), minus {e.claim:g}", V["share", n, "recommended", "quarter", SPANS[-1], harm, tp] - e.claim) for n in (0, 1)]
    claims += [(f"{title[n]}: healthy windows reported in the one of the two matrices with more, minus {e.level_kept:g}", V["healthy", n, "quarter", 1, tp] - e.level_kept) for n in (0, 1)]
    claims += [(f"ResNet-18, first layer: sign bit stuck (mean of both values) found by the row reads of both signs, minus {e.claim:g}", 0.5 * (V["reads", "dac_7_0", "both", tp] + V["reads", "dac_7_1", "both", tp]) - e.claim)]
    rows["primary"] = claims_table([(w, v[np.isfinite(v)] if np.isfinite(v[0]) else np.zeros(2)) for w, v in claims], e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def known(net, look, c, k):
    """Classes without a fault that E14.7, E14.8 and E18.1 gave to a batch of these images at 10^4 t0."""
    for d, kinds in ((E147_RUN, ("use",) if look == "use" else ("further",)), (E148_RUN, () if look == "use" else ("third", "rest"))) if net == "resnet" else ((E181_RUN, (look,)),):
        for kind in kinds:
            p = ROOT / d / "partial" / f"{kind}_{c}_{k}.npz"
            if p.exists():
                return np.load(p)["ref"]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/E14.12")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = E1412Config()
    if args.smoke:
        e = dataclasses.replace(e, chips=2, sites=(1, 0, 1, 0), every=(1, 1, 6, 1), row_sites=1, dev_draws=(0, 4, 1, 2), read_draws=100, n_first=50, n_further=50, n_dev=100, first_look=0.02, n_boot=100)
    e = dataclasses.replace(e, workers=args.workers)
    runs = [ROOT / r for r in (E17_RUN, E1715_RUN, E1716_RUN, E147_RUN, E148_RUN, E181_RUN)]
    plan3 = plan17(runs[0])
    own = ("E14.12/E14_12_first_and_last.py", "E14.12/E14_12_config.py", "E14.12/E14_12_protocol.md", "E14.12/independent/e1412_check.py", "E14.7/E14_7_accuracy_cost.py", "E14.7/E14_7_config.py", "E14.7/E14_7_layer.c", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py",
           "E17.7/E17_7_tile_median.py", "E17.10/E17_10_renewal_interval.py", "E17.15/E17_15_test_inferences.py", "E17.15/E17_15_config.py", "E17.16/E17_16_partial_tiles.py", "E17.16/E17_16_config.py", "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c",
           "E18.1/E18_1_fault_cost.py", "E18.1/E18_1_config.py", "E18.5/E18_5_row_faults.py", "E14.6/E14_6_row_reads.py", "E14.6/E14_6_config.py", "E14.4/E14_4_costly_faults.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs] + [runs[0] / "partial" / "blocks.json"] + sorted((runs[0] / "records").glob("cal_*.npz")) + sorted((runs[1] / "records").glob("resnet_dev_*.npz"))
                           + [runs[2] / "records" / "design.npz"] + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    missing = [k for k, v in h0.items() if v is None]
    if missing and not args.smoke:
        print("E14.12: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e14_12": {k: v for k, v in dataclasses.asdict(e).items() if k != "workers"}, "e18": dataclasses.asdict(C18), "corr": CORR, "runs": [r.name for r in runs], "matrices": MATRICES, "rules": RULES, "shares": SHARES, "spans": SPANS, "column": COLUMN, "checksum": CHECKSUM,
                                  "row": ROW, "numbers": NUMBERS, "harm": HARM, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(MATRICES)} matrices, {e.chips} chips of each network, up to {e.n_further} further images")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    e17c, e15, e14 = plan3
    e147._LIB, e18._LIB = e147.compiled(), e18.compiled()
    D17, D18 = e17.Design(e17c, e14, e15), e18.Design(C18, e14, e15)
    band._D = e147._D = D17
    e18._D = e181._D = D18
    _M[:] = [Matrix(i, D17 if m[0] == "resnet" else D18, plan3, e) for i, m in enumerate(MATRICES)]
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e.t))
    laws = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    for M in _M:
        A = [Tile(M, b, np.random.SeedSequence([0])) for b in range(len(M.tiles))]
        M.law = [(band.Law if M.net == "resnet" else e18.Law)(a.W, a.p, a.q, laws, e.t, C18.law_draws, e14, e15, E9Config(), (e.seed_base, 5, M.i, b)) for b, a in enumerate(A)]
    log.info("networks and laws ready: %s (%.0f s)", "; ".join(f"{M.name} {len(M.tiles)} tiles, {len(M.sites(M.chips[0]))} columns with a fault per chip" for M in _M), time.perf_counter() - t0)
    chips = [_M[0].chips, _M[2].chips]
    pooled([("free", f"free_{net}_0_{c}_0", net, 0, c, 0, e, run_dir) for net in NETS for c in range(e.chips)] + [("free", f"free_{net}_1_{c}_{ti}", net, 1, c, ti, e, run_dir) for n, net in enumerate(NETS) for c in chips[n] for ti in range(len(e.t))], e, log, t0, worker)
    pooled([("reads", "reads", e, run_dir)] + [("dev", f"dev_{i}_{c}", i, c, e, run_dir) for i in (1, 2, 3) for c in range(e.chips)] + [("tile", f"tile_{M.i}_{c}", M.i, c, e, run_dir) for M in _M for c in M.chips], e, log, t0, worker)
    parts = lambda n: math.ceil(n / (e.batch * e.batches))  # noqa: E731
    # losses in the first matrices: every case on the images in use, and on the further ones those that lose enough of them
    n_case = [len(_M[2 * n].sites(chips[n][0])) * NC + _M[2 * n].n_rows * len(ROW) for n in (0, 1)]
    pooled([("loss", f"loss_{net}_use_{c}_{k}", net, "use", c, k, list(range(n_case[n])), e, run_dir) for k in range(parts(e.n_first)) for n, net in enumerate(NETS) for c in chips[n]], e, log, t0, worker)
    jobs, tp = [], e.t.index(e.t_loss)
    for n, net in enumerate(NETS):
        use = np.zeros((e.chips, n_case[n]), int)
        for d, c in enumerate(chips[n]):
            for k in range(parts(e.n_first)):
                z = np.load(run_dir / "partial" / f"loss_{net}_use_{c}_{k}.npz")
                use[d] += int((z["ref"] == z["label"]).sum()) - (z["pred"] == z["label"]).sum(axis=1)
        on = use >= math.ceil(e.first_look * e.n_first - 1e-9)
        log.info("%s, first matrix: %d of %d cases go on to the further images", net, on.sum(), on.size)
        jobs += [("loss", f"loss_{net}_further_{c}_{k}", net, "further", c, k, np.nonzero(on[d])[0].tolist(), e, run_dir) for k in range(parts(e.n_further)) for d, c in enumerate(chips[n]) if on[d].any()]
    pooled(sorted(jobs, key=lambda j: j[5]), e, log, t0, worker)
    # checks
    bad = [0, 0, 0]
    for n, net in enumerate(NETS):
        for c in chips[n]:
            z = np.load(run_dir / "partial" / f"free_{net}_1_{c}_{tp}.npz")
            for look, a, size in (("use", 0, e.n_first), ("further", e.n_first, e.n_further)):
                for k in range(size // e.batch):
                    was, now = known(net, look, c, k), z["ref"][a + k * e.batch:a + (k + 1) * e.batch]
                    if was is not None:
                        bad = [bad[0] + int((was != now).sum()), bad[1] + len(now), bad[2]]
                for p in (run_dir / "partial").glob(f"loss_{net}_{look}_{c}_*.npz"):
                    b = a + int(p.stem.split("_")[-1]) * e.batch * e.batches
                    was = np.load(p)["ref"]
                    bad[2] += int((was != z["ref"][b:b + len(was)]).sum())
    log.info("R0: classes without a fault at 10^4 t0 that differ from those of E14.7, E14.8 and E18.1: %d of %d; from pass to pass of this run: %d", *bad)
    log.info("R0: first layer on the array of E17.16, chip %d, 10^4 t0: largest difference of a window %.1e", chips[0][0], as_before(chips[0][0], run_dir))
    codes = np.array([[np.load(run_dir / "records" / f"tile_{M.i}_{c}.npz")[f"codes_{ti}"] for c in M.chips for ti in range(len(e.t))] for M in _M]).sum(axis=1)
    log.info("R0: codes of the data columns on the arrays that differ from those of the matrix in the network: %s", ", ".join(f"{M.name} {a} of {b}" for M, (a, b) in zip(_M, codes)))
    again = [(np.load(run_dir / "partial" / f"loss_{net}_use_{chips[n][0]}_0.npz"), loss_job(net, "use", chips[n][0], 0, list(range(n_case[n]))[:3], e)) for n, net in enumerate(NETS)]
    a, b = tile_job(1, chips[0][0], e, run_dir), np.load(run_dir / "records" / f"tile_1_{chips[0][0]}.npz")
    log.info("R2: three faults of the first part of both networks and the classifier of one chip computed again, every record equal: %s", all(np.array_equal(x["pred"][:3], y["pred"]) and np.array_equal(x["pred_lead"][:3], y["pred_lead"]) for x, y in again) and all(np.array_equal(a[k], b[k]) for k in b))
    for name, x in tables(run_dir, e, log).items():
        for r in x if name != "cases" else []:
            if name in ("cost", "rows", "primary") or (r.get("limits", "quarter") == "quarter" and r["t_rel"] == e.t_loss and (r.get("rule") in (None, "recommended") or r["matrix"] != "both") and r.get("groups", "nine") in ("nine", "healthy", "harmful") and r.get("faults", "above 1 point") == "above 1 point"):
                log.info("%s: %s", name, ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
