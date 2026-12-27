#!/usr/bin/env python3
"""Independent check of an E18.1 run, written from experiments/E18.1/E18_1_protocol.md and the plan; the experiment code is not used.
Network, chips and fault sites are those of the check of E18 (devices and sites: check of E17), the reports come from the records of E18.

  A  hashed inputs, plan against the protocol, shape of the records, images and labels, classes without a fault against E18, classes against the sign
     of the lead, whole passes, which case took the second look and why
  B  a sample of cases through the network: every fault in every matrix of the last block, the cases with the largest change in every other matrix and for
     every kind and fault, and cases of the second look. A sum at the edge between two codes can fall to either side, and later layers pass that on:
     any change, even that of bit 0, moves the lead of an image by up to 0.2 in the root mean square. So the lead is not compared image by image.
       size   sum of recorded change x change here, over the sum of squares of the change here without that of its rounding (products of different orders
              of summation): 1 if the fault is the same, near 0 if it is in another column
       place  where the record lies between the fault of the protocol (1) and a wrong one (-1): next column, other polarity, stuck at the other
              value, neighbouring bit. Its standard error says whether the sample can tell them apart
     Both have to be 1 within four standard errors (five for a single case), images taken as independent. In the last block the noise is smallest, so
     small faults are judged there
  C  reports of every case and of the healthy groups from the records of E18, limits set again in every replicate, sample against detection.csv of E18;
     cases of the second look, cases.csv, accuracy.csv
  D  coverage.csv, rest.csv, faults.csv, kinds.csv with their intervals, primary.csv. A window within rounding of its limit can fall to either side

    python experiments/E18.1/independent/e181_check.py --run results/E18.1/<runstamp> [--chips 4] [--plant]

--plant changes records and tables in memory, one at a time, and shows that the check finds each change."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "E18" / "independent"))
import e18_check as c18  # noqa: E402  (first: it sets the number of threads)
from e18_check import GMIN, K, KINDS, LEVELS, LIMIT, LOG, M, ROWS, TOKENS, adc, draws, equal, erf, read_state, same_version, set_bit, site, ss, table  # noqa: E402

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

# ---- the protocol ----
FULL = {"seed_base": 20261380, "chips": 8, "full_chips": 2, "floor_every": 8, "n_first": 250, "n_further": 2000, "second_look": 0.008, "harm": 0.01, "harm_other": [0.005, 0.02],
        "harm_sure": 0.005, "n_boot": 1000}
ALWAYS = {"t": 1e4, "batch": 50, "lead": -0.03, "hidden": 0.5, "alpha_window": 0.01, "alpha_run": 0.05, "level": 0.95}
RULES = {"constant": ("zero", "constant"), "law": ("probe", "law"), "median": ("probe", "median")}
NINE = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
FAULTS = NINE + ["adc_0_1"]                                                  # the last one is the floor
FLOOR, LIMITS, SPANS, SHARE = len(NINE), ("t0", "matched"), (1, 10), 0.005     # SHARE: windows of t0 above each of the two limits, `full`

# ---- what may differ ----
SHARES, POINTS = 1e-7, 2e-6        # tables: shares and points, which the run keeps in 32 bits
ERRORS, SPREAD = 4.0, 3.0          # standard errors; scatter of a case over that between two orders of summation in its block
CLEAR = 0.8                        # a case tells one column from another if its size is known within this
LAST, REST = 2, 12                 # batches per chip for every fault in the last block; cases per chip of the second look
OPEN, ORDERS = 4, 4                # the open line, whose change is small: batches there, orders of summation; all other cases in two orders


def rms(x, axis=None):
    return np.sqrt((np.asarray(x, float) ** 2).mean(axis=axis))


def lead(s, y):
    """Score of the right class minus the best of the others."""
    k, rest = np.arange(len(s)), s.astype(float)
    rest[k, y] = -np.inf
    return s[k, y] - rest.max(axis=1)


class Run:
    """Files of the run and of the run of E18 that it uses; a value in `new` stands for the one in the file."""

    def __init__(self, path):
        self.path, self.new, self.kept = path, {}, {}
        self.cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.plan, self.e = self.cfg["plan"], self.cfg["plan"]["e181"]
        self.e18 = c18.Run(REPO / self.plan["run"])
        self.net, self.age, self.seed, self.smoke = c18.Net(self.e18), self.e18.T.index(self.e["t"]), self.e["seed_base"], self.plan["smoke"]
        self.tiles, e = self.net.tiles[1], self.e18.e
        order, a = ss(self.e18.seed, 0).permutation(len(self.net.y)), 2 * (e["n_store"] + e["n_use"]) + e["n_store"]
        self.n = {"use": self.e["n_first"], "further": self.e["n_further"]}
        self.images = {"use": self.net.images[3][:self.n["use"]], "further": order[a:a + self.n["further"]]}
        self.batches = {k: math.ceil(n / self.e["batch"]) for k, n in self.n.items()}

    def table(self, name):
        return self.new.get(name) or self.kept.setdefault(name, table(self.path / f"{name}.csv"))

    def look(self, k, c):
        """Records of a look on a chip, batches joined; cases: of every batch."""
        if (k, c) not in self.kept:
            z = [np.load(self.path / "partial" / f"{k}_{c}_{i}.npz") for i in range(self.batches[k])]
            self.kept[k, c] = {n: [x[n] for x in z] if n in ("cases", "whole") else np.concatenate([x[n] for x in z], axis=-1) for n in z[0].files}
        return self.new.get((k, c), self.kept[k, c])

    def floor(self, t, c):
        """Whether bit 0 is stuck in this tile: every tile of the first chip, every eighth one of the others."""
        return c == 0 or t % self.e["floor_every"] == 0

    def part(self, i):
        return slice(i * self.e["batch"], (i + 1) * self.e["batch"])


# ---- the network with a fault ----
class Chip:
    """A chip in use, for passes that start again at the block of a fault. A fault: matrix, first row of its tile, column, name, polarity of the open line."""

    def __init__(self, R, D, c):
        self.net, self.D, self.G = R.net, D, {}
        gain = R.e18.partial(1, c, f"gain_{R.age}")
        self.f = {n: np.float32(g * R.net.a[n] * R.net.big[n] / (1 - GMIN)) for n, g in zip(R.net.names, gain)}
        for n in R.net.names:
            d, z = R.net.devices(1, c, n), R.net.noise(1, c, n, 2 + 2 * R.age)
            P, N = read_state(d[0], d[2], R.e["t"], z[0]), read_state(d[1], d[3], R.e["t"], z[1])
            self.G[n] = [(x / LEVELS).astype(np.float32) for x in (P - N, P, -N)]
        self.sorted = [None] * (ORDERS + 1)

    @staticmethod
    def order(o, x, axis=0):
        """The rows of a tile in an order of summation: as they are, reversed, or drawn."""
        i = [np.arange(x.shape[axis]), np.arange(x.shape[axis])[::-1]][o] if o < 2 else np.random.default_rng(o).permutation(x.shape[axis])
        return np.take(x, i, axis=axis)

    def layer(self, n, u, o, fault):
        k, y, q = self.net.codes(n, u.reshape(-1, u.shape[-1])), 0.0, self.D[n]
        if self.sorted[o] is None:
            self.sorted[o] = {m: [self.order(o, g[0][r:r + ROWS]) for r in range(0, len(g[0]), ROWS)] for m, g in self.G.items()}
        for i, r in enumerate(range(0, k.shape[1], ROWS)):
            v = self.order(o, k[:, r:r + ROWS], 1)
            x = adc(v @ self.sorted[o][n][i], q[i], 8)
            if fault and fault[:2] == (n, r):
                *_, j, f, pol = fault
                # open line: the devices of the polarity `pol` no longer count, 0 the positive ones
                x[:, j] = adc(v @ self.order(o, self.G[n][2 - pol][r:r + ROWS, j]), q[i, j], 8) if f == "data_line_open" else set_bit(x[:, j], int(f[4]), int(f[6]))
            y = y + x * q[i]
        return (y * self.f[n]).reshape(*u.shape[:-1], -1) + self.net.w[n + ".bias"]

    def start(self, idx, o):
        """Tokens at the input of the first block."""
        net, n = self.net, len(idx)
        x = np.einsum("oi,ncij,pj->ncop", net.up, net.x[idx] / 127.5 - 1.0, net.up, optimize=True).astype(np.float32)
        x = self.layer("patch_embed.proj", x.reshape(n, 3, 8, 16, 8, 16).transpose(0, 2, 4, 1, 3, 5).reshape(n, 64, 768), o, None)
        return np.concatenate([np.broadcast_to(net.w["cls_token"], (n, 1, 192)), x], axis=1) + net.w["pos_embed"]

    def run(self, x, o, fault=None, keep=None):
        """Class scores from the input of the block of the fault, or of the first one; keep: takes the inputs of all blocks."""
        net, n = self.net, len(x)
        for b in range(int(fault[0].split(".")[1]) if fault else 0, 12):
            if keep is not None:
                keep.append(x)
            p = f"blocks.{b}."
            q, k, v = self.layer(p + "attn.qkv", net.norm(x, p + "norm1"), o, fault).reshape(n, TOKENS, 3, 3, 64).transpose(2, 0, 3, 1, 4)
            if b == 11:                                                                                # only the class token is read after this
                q, x = q[:, :, :1], x[:, :1]
            s = q @ k.swapaxes(-1, -2) / np.float32(8)
            s = np.exp(s - s.max(axis=-1, keepdims=True))
            x = x + self.layer(p + "attn.proj", (s / s.sum(axis=-1, keepdims=True) @ v).transpose(0, 2, 1, 3).reshape(n, -1, 192), o, fault)
            h = self.layer(p + "mlp.fc1", net.norm(x, p + "norm2"), o, fault)
            x = x + self.layer(p + "mlp.fc2", h * (np.float32(0.5) * (1 + erf(h * np.float32(math.sqrt(0.5))))), o, fault)
        return self.layer("head", net.norm(x[:, :1], "norm"), o, None)[:, 0]


def fault_of(R, b, c, f, wrong=None):
    """The fault f in the column that E18 gave to the tile b on the chip c, or a wrong one."""
    n, r, k = R.tiles[b]
    p, f = site(R.e18.seed, b, c, ROWS, K), FAULTS[f]
    j, pol = p["j1"], p["pol"]
    if wrong == "column":
        j = (j + 1) % M
    elif wrong == "polarity":
        pol = 1 - pol
    elif wrong == "value":
        f = f[:-1] + str(1 - int(f[-1]))
    elif wrong == "bit":
        f = f"adc_{int(f[4]) - 1}_{f[6]}"
    return n, r, k + p["g"] * M + j, f, pol


class Sample:
    """The sampled cases, carried through the network in several orders of summation. rows: (look, chip, batch, tile, fault, wrong) -> change of the lead,
    order x image, and classes; base: (look, chip, batch) -> lead and classes without a fault."""

    def __init__(self, R, D, chips):
        self.R, self.D, self.rows, self.base = R, D, {}, {}
        self.block = np.array([int(t[0].split(".")[1]) for t in R.tiles])
        self.kind = [t[0].split(".")[-1] for t in R.tiles]
        self.last = np.nonzero(self.block == self.block.max())[0]
        n = R.e["chips"]
        self.chips = sorted({round(i * (n - 1) / max(chips - 1, 1)) for i in range(chips)})
        for i, c in enumerate(self.chips):
            chip, want = Chip(R, D, c), {}
            first = R.batches["use"]
            turn = [(i + j) % first for j in range(min(OPEN, first))]
            for j, b in enumerate(turn):                                                               # last block
                for t in self.last:
                    for f in range(FLOOR + R.floor(t, c)) if j < LAST else (0,):
                        want.setdefault(("use", b), []).append((t, f, None))
                        want["use", b] += [(t, f, w) for w in {0: ("column", "polarity"), 2: ("column",), 6: ("column",)}.get(f, ())]
            z, b = R.look("use", c), turn[0]                                                           # the other blocks: largest change of every matrix, and of every kind and fault
            size, case = rms((z["pred_lead"].astype(float) - z["ref_lead"])[:, R.part(b)], axis=1), z["cases"][0]
            for t in range(len(R.tiles)):
                if t % len(self.chips) == i and self.block[t] != self.block.max():
                    j = max(np.nonzero(case[:, 0] == t)[0], key=lambda j: size[j])
                    want["use", b].append((t, int(case[j, 1]), None))
            for m, (k, f) in enumerate((k, f) for k in KINDS for f in range(FLOOR)):
                if m % len(self.chips) == (i + m // FLOOR) % len(self.chips):
                    j = max((j for j, (t, g) in enumerate(case) if g == f and self.kind[t] == k and self.block[t] != self.block.max()), key=lambda j: size[j])
                    want["use", b].append((int(case[j, 0]), f, None))
            want["use", b].append((0, FLOOR, None))
            z, b = R.look("further", c), i * R.batches["further"] // len(self.chips)                  # second look: largest changes, one per matrix
            size, case, seen = rms((z["pred_lead"].astype(float) - z["ref_lead"])[:, R.part(b)], axis=1), z["cases"][0], set()
            for j in np.argsort(-size, kind="stable"):
                t = int(case[j, 0])
                if t not in seen and len(seen) < REST:
                    want.setdefault(("further", b), []).append((t, int(case[j, 1]), None))
                    seen.add(t)
            for (k, b), cases in want.items():
                self.base[k, c, b], rows = self.carry(chip, (k, c, b), dict.fromkeys(cases))
                self.rows.update({(k, c, b, *case): v for case, v in rows.items()})

    def carry(self, chip, at, cases, orders=None):
        """Lead and classes without a fault, and per case the change of the lead and the classes, order of summation x image."""
        R, idx = self.R, self.R.images[at[0]][self.R.part(at[2])]
        y, last = R.net.y[idx], self.block.max()
        number = lambda t, f: ORDERS if f == 0 and self.block[t] == last else 2  # noqa: E731
        orders = orders or range(max(number(t, f) for t, f, _ in cases))
        kept = [[] for _ in orders]
        s = [chip.run(chip.start(idx, o), o, keep=k) for o, k in zip(orders, kept)]
        base = np.array([lead(x, y) for x in s])
        out, plain = {}, np.array([x.argmax(axis=1) for x in s])
        for t, f, wrong in cases:
            s = [chip.run(k[self.block[t]], o, fault_of(R, t, at[1], f, wrong)) for o, k in list(zip(orders, kept))[:number(t, f)]]
            out[int(t), f, wrong] = np.array([lead(x, y) for x in s]) - base[:len(s)], np.array([x.argmax(axis=1) for x in s])
        return (base, plain), out

    def record(self, key):
        """Recorded change of the lead and classes of a case on the images of a batch."""
        k, c, b, t, f = key[:5]
        z = self.R.look(k, c)
        j, p = self.where(k, c)[t, f], self.R.part(b)
        return z["pred_lead"][j, p].astype(float) - z["ref_lead"][p], z["pred"][j, p]

    def where(self, k, c):
        return self.R.kept.setdefault(("where", k, c), {(int(t), int(f)): j for j, (t, f) in enumerate(self.R.look(k, c)["cases"][0])})

    def judge(self):
        """Compares the sample with the records."""
        R, right = self.R, {k: v for k, v in self.rows.items() if k[5] is None}
        # without a fault
        old = {k: (R.look(*k[:2])["ref_lead"][R.part(k[2])].astype(float), R.look(*k[:2])["ref"][R.part(k[2])]) for k in self.base}
        x, m = np.concatenate([old[k][0] for k in old]), np.concatenate([self.base[k][0][:2] for k in old], axis=1)
        a, b = rms(x - m[0]), rms(m[1] - m[0])
        where = f"{len(self.chips)} chips, {len(old)} batches"
        LOG.line(f"B {where}: lead without a fault", x.size, int(not a <= 1.5 * b), f"[scatter {a:.3f}, between two orders of summation {b:.3f}, size of the lead {rms(x):.2f}]")
        self.classes(f"B {where}: classes without a fault", [(old[k][1], self.base[k][1]) for k in old])
        # with a fault, case by case
        e, d = {k: self.record(k) for k in right}, {k: v[0] for k, v in right.items()}
        self.classes(f"B {len(right)} cases: classes with a fault", [(e[k][1], right[k][1]) for k in right])
        level = {b: rms([rms(d[k][0] - d[k][1]) for k in d if self.block[k[3]] == b]) for b in set(self.block[[k[3] for k in d]])}
        far = [k for k in d if rms(e[k][0] - d[k][0]) > max(SPREAD * max(level[self.block[k[3]]], rms(d[k][0] - d[k][1])), 0.6 * rms(d[k]))]      # another column: 1.4 times the change
        x = [rms([rms(v) for v in w]) for w in ([e[k][0] - d[k][0] for k in d], [v[0] - v[1] for v in d.values()], [v[0] for v in e.values()])]
        LOG.line(f"B {len(right)} cases: change of the lead by the fault, scatter case by case", len(d), len(far),
                 f"[over all {x[0]:.3f}, between two orders {x[1]:.3f}, size of the change {x[2]:.3f}]")
        clear, off = {}, []
        for k in d:
            q, tol = self.size([(e[k][0], d[k])])
            if tol < CLEAR and self.square(d[k]).mean() > level[self.block[k[3]]] ** 2:                # and larger than the noise
                clear[k] = q
                off += [k] if abs(q - 1) > 1.25 * tol else []                                          # five standard errors, as there are hundreds of cases
        for k in {*far, *off}:
            LOG.say(f"    {k[0]}, chip {k[1]}, batch {k[2]}, {R.tiles[k[3]][0]} (tile {k[3]}), {FAULTS[k[4]]}: change {rms(e[k][0]):.3f}, here {rms(d[k][0]):.3f}, "
                    f"scatter {rms(e[k][0] - d[k][0]):.3f}")
        kinds, middle = {self.kind[k[3]] for k in clear}, np.median(list(clear.values()) or [math.nan])
        LOG.line("B size of the change, cases in which it is above the noise and tells one column from another", len(clear), len(off) + len(set(self.kind) - kinds),
                 f"[{len({R.tiles[k[3]][0] for k in clear})} matrices, {len({k[4] for k in clear})} faults, {sum(k[0] == 'further' for k in clear)} of the second look; middle {middle:.2f}]")
        # last block, fault by fault
        lost = {}
        for f, name in enumerate(FAULTS):
            keys = [k for k in d if k[4] == f and self.block[k[3]] == self.block.max() and k[0] == "use"]
            if f == FLOOR:
                a, b = rms([e[k][0] for k in keys]), rms([d[k] for k in keys])
                LOG.line(f"B last block, {name}, the floor: root mean square of the change", len(keys), int(not 0.6 < a / b < 1.6), f"[{a:.3f}, here {b:.3f}; too small to tell the column]")
                continue
            q, tol = self.size([(e[k][0], d[k]) for k in keys], keys)
            note = [f"size {q:.2f} within {tol:.2f}" if tol < 2 else "size too small to tell"]
            bad = int(tol < 2 and abs(q - 1) > tol)
            others = {w: {k: self.rows.get((*k[:5], w)) for k in keys} for w in ("column", "polarity")}
            if f:
                others["value"] = {k: right.get((*k[:4], f + (1 if f % 2 else -1), None)) for k in keys}
                others["neighbouring bit"] = {k: right.get((*k[:4], f + (2 if f < FLOOR - 2 else -2), None)) for k in keys}
            for w, v in others.items():
                on = [k for k in keys if v[k] is not None]
                if on:
                    q, tol = self.place([(e[k][0], d[k], v[k][0]) for k in on], on)
                    if tol < 2:
                        note.append(f"other {w} {q:+.2f} within {tol:.2f}")
                        bad += abs(q - 1) > tol
                    else:
                        note.append(f"other {w} not told")
                        lost[name, w] = tol
            LOG.line(f"B last block, {name}", len(keys), bad, f"[{'; '.join(note)}]")
        LOG.line("B wrong faults that the last block does not tell from the right one", len(FAULTS), 0 if R.smoke else sum(w != "neighbouring bit" for _, w in lost),
                 f"[{', '.join(' '.join(x) for x in lost) or 'none'}]")

    @staticmethod
    def classes(what, pairs):
        old, new = np.concatenate([p[0] for p in pairs]), np.concatenate([p[1][:2] for p in pairs], axis=1)
        n, n2 = int((old != new[0]).sum()), int((new[0] != new[1]).sum())
        LOG.line(what, old.size, n if n > 2 * n2 + 0.02 * old.size else 0, f"[{n} changed by rounding (two orders {n2})]")

    @staticmethod
    def ratio(num, den, keys):
        """Ratio of two sums and its tolerance: rounding is independent from image to image, but not from case to case on the same images."""
        q, part = sum(x.sum() for x in num) / (sum(x.sum() for x in den) or 1e-12), {}
        for k, a, b in zip(keys or range(len(num)), num, den):
            k = k[:3] if keys else k
            part[k] = part.get(k, 0) + a - b                                                           # the ratio is 1 if the fault is right
        s = sum(x.sum() for x in den)
        return q, 0.02 + ERRORS * math.sqrt(sum(float((x ** 2).sum()) for x in part.values())) / max(s, 1e-12)

    @staticmethod
    def square(d):
        """Square of the change without that of its rounding: mean product of two different orders of summation."""
        n = len(d)
        return (d.sum(axis=0) ** 2 - (d ** 2).sum(axis=0)) / (n * (n - 1))

    def size(self, pairs, keys=None):
        return self.ratio([e * d.mean(axis=0) for e, d in pairs], [self.square(d) for _, d in pairs], keys)

    def place(self, trios, keys):
        return self.ratio([e * (r - w).mean(axis=0) - (self.square(r) - self.square(w)) / 2 for e, r, w in trios], [self.square(r - w) / 2 for _, r, w in trios], keys)


# ---- parts of the check ----
def losses(z):
    """Case x image: right without the fault minus right with it."""
    return (z["ref"] == z["label"]).astype(np.int8) - (z["pred"] == z["label"]).astype(np.int8)


def reach(v, own, W, share):
    """Per replicate the smallest value at which the weight of the values up to it reaches the share."""
    i = np.argsort(v, kind="stable")
    v, own, out = v[i], own[i], np.empty(len(W))
    for r, w in enumerate(W):
        c = np.cumsum(w[own])
        out[r] = v[np.searchsorted(c, share * c[-1] - 1e-9)]
    return out


class Reports:
    """Share of the windows of 100 and of the runs of ten windows above a limit. S: rule, limits, windows -> case x replicate, cases ordered by tile, chip and
    fault; H: the same for the healthy groups, tile x replicate. near: every limit raised by this share. alter: another definition, to plant an error."""

    def __init__(self, R, near=0.0, alter=None):
        self.R, e, E = R, R.e, R.e18
        kind = [np.array([t[0].split(".")[-1] for t in R.net.tiles[s]]) for s in (0, 1)]
        self.kind, (Wd, self.Wu) = kind[1], [draws(list(kind[s]), e["n_boot"], R.seed, 11, s) for s in (0, 1)]
        Wd = np.ones_like(Wd) if alter == "limits of the sample" else Wd
        share = SHARE / 4 if alter == "limits of a quarter of the share" else SHARE
        B, C, n, self.S, self.H = e["n_boot"] + 1, e["chips"], len(self.kind), {}, {}
        at = [c18.FAULTS.index(f) for f in NINE]
        for rule, (centre, width) in RULES.items():
            o = c18.CENTRES.index(centre)
            for k in KINDS:
                dev, use, X = np.nonzero(kind[0] == k)[0], np.nonzero(self.kind == k)[0], {}
                L = []                                                                                 # the two limits, replicate by replicate
                for j in (0, 1):
                    v = [E.record(0, b)["healthy"][o, 0, ..., j].astype(float).ravel() for b in dev]
                    L.append(reach(np.concatenate(v), np.repeat(dev, [x.size for x in v]), Wd, 1 - share) * (1 + near))
                for b in use:
                    z = E.record(1, b)
                    now, then = z["ms"][o, R.age], z["ms"][o, 0]
                    f = {"constant": np.ones(len(now)), "law": z["rho"][o, R.age], "median": np.median(np.sqrt(now / then), axis=1)}[width]          # one width per chip
                    X[b] = [np.stack([np.moveaxis(z[y][o, R.age][..., j].astype(float), 1, 2)[:, g] / f[:, None, None] ** (1 + j) for j in (0, 1)])
                            for y, g in (("healthy", slice(None)), ("faulty", at))]                    # sum x chip x group or fault x window
                level = lambda x: np.maximum(x[0] / L[0][0], np.sqrt(x[1] / L[1][0]))  # noqa: E731,B023
                worst = lambda x, sp: x.reshape(*x.shape[:-1], -1, sp).max(axis=-1)  # noqa: E731
                for sp, alpha in zip(SPANS, (e["alpha_window"], e["alpha_run"])):
                    v = [worst(level(X[b][0]), 1 if alter == "factor of the windows for the runs" else sp).ravel() for b in use]
                    alpha = e["alpha_window"] if alter == "factor of the windows for the runs" else alpha
                    # over the limits of the sample, set again on the drawn tiles
                    factor = reach(np.concatenate(v), np.repeat(use, [x.size for x in v]), self.Wu, 1 - alpha) * (1 + near)
                    for b in use:
                        for i, x in enumerate(X[b]):
                            high = level(x)[None] if sp == 1 else worst(level(x), sp)[None]
                            matched = np.stack([(high[0] > q).mean(axis=-1) for q in factor], axis=-1)
                            t0 = np.stack([worst((x[0] > p) | (x[1] > q), sp).mean(axis=-1) for p, q in zip(*L)], axis=-1)
                            for lim, y in (("t0", t0), ("matched", matched)):
                                if i:
                                    self.S.setdefault((rule, lim, sp), np.empty((n, C, FLOOR, B), np.float32))[b] = y[:C]
                                else:
                                    self.H.setdefault((rule, lim, sp), np.empty((n, B)))[b] = y.mean(axis=(0, 1))
        self.S = {k: v.reshape(-1, B) for k, v in self.S.items()}


class Tables:
    """Every table from the records and the reports."""

    def __init__(self, R, Q, alter=None):
        self.R, self.Q, self.want, e = R, Q, {}, R.e
        n, C, B, self.B = len(R.tiles), e["chips"], e["n_boot"], e["n_boot"]
        self.keys = [(t, c, f) for t in range(n) for c in range(C) for f in range(FLOOR)] + [(t, c, FLOOR) for t in range(n) for c in range(C) if R.floor(t, c)]
        at, N = {k: i for i, k in enumerate(self.keys)}, len(self.keys)
        X = {k: np.zeros((N, R.n[k]), np.float32) for k in R.n}
        self.took, self.lead = np.zeros(N, bool), np.full(N, math.nan)
        for c in range(C):
            for k in X:
                z = R.look(k, c)
                i = [at[int(t), c, int(f)] for t, f in z["cases"][0]]
                X[k][i] = losses(z)
                if k == "use":
                    self.lead[i] = (z["pred_lead"].astype(float) - z["ref_lead"]).mean(axis=1)
                else:
                    self.took[i] = True
        r = ss(R.seed, 12)
        W = {k: np.concatenate([np.ones((1, m)), r.multinomial(m, np.full(m, 1 / m), size=B)]).astype(np.float32) for k, m in R.n.items()}
        self.L = {k: np.rint(X[k] @ W[k].T) for k in X}                                                # images lost, case x replicate
        self.lost, self.changed = {k: v[:, 0].astype(int) for k, v in self.L.items()}, {k: np.abs(v).sum(axis=1).astype(int) for k, v in X.items()}
        self.tile, self.chip, self.fault = np.array(self.keys).T
        self.nine, self.w = self.fault < FLOOR, Q.Wu[:, self.tile].T.astype(np.float32)
        self.most = {h: round(h * R.n["further"]) for h in (e["harm"], *e["harm_other"])}               # a harmful case loses more images than this
        lost, m, further = self.lost["further"], self.most[e["harm"]], R.n["further"]
        if alter == "harmful on both looks":
            lost, m, further = lost + self.lost["use"], round(e["harm"] * (R.n["use"] + further)), R.n["use"] + further
        self.harm = self.took & (lost > m)
        self.chosen = self.nine & ((self.lost["use"] >= e["second_look"] * R.n["use"] - 1e-9) | (self.lead < e["lead"]))         # by their loss or their lead
        # none of the changed images has a cost: more than m lost of k changed ones, each lost with the share that the floor shows on the chip
        def tail(k, p):
            return sum(math.comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(k + 1) if 2 * i - k > m - (alter == "as many as the threshold"))
        floor = [~self.nine & (self.chip == c) for c in range(C)]
        self.share = [0.5 if alter == "even sides" else (X["further"][i] > 0).sum() / max(1, np.abs(X["further"][i]).sum()) for i in floor]
        self.floor = [float(self.lost["further"][i].mean()) * 100 / R.n["further"] for i in floor]
        self.chance = np.array([tail(int(k), self.share[c]) if t else 0.0 for k, c, t in zip(self.changed["further"], self.chip, self.took)])
        # lower end of the interval of the loss above harm_sure: 1.96 standard errors of a mean over images that each count 1, 0 or -1
        lost, further = self.lost["further"], R.n["further"]
        self.sure = self.took & (lost - 1.959964 * np.sqrt(self.changed["further"] - lost ** 2 / further) > e["harm_sure"] * further)
        self.S, self.m = Q.S, int(self.nine.sum())                                                     # reports only of the nine faults, which come first
        self.hidden = {k: np.r_[v[:, 0] < e["hidden"], np.zeros(N - self.m, bool)] for k, v in self.S.items() if k[2] == SPANS[1]}
        self.coverage(alter)
        self.others(alter)

    def free(self):
        """Keeps the tables alone."""
        self.S = self.Q = self.L = self.cover = self.w = None
        return self

    def ends(self, v):
        """Sample, interval, replicates that are not defined; no interval if they are more than 5 %."""
        v = np.asarray(v, float)
        some, no = v[1:][~np.isnan(v[1:])], int(np.isnan(v[1:]).sum())
        half = (1 - self.R.e["level"]) / 2
        return [float(v[0]), *(np.quantile(some, [half, 1 - half]) if no <= 0.05 * self.B else [math.nan] * 2), no]

    def mean(self, v, on, w=None):
        """Mean over the cases of a set, a tile counted as often as it was drawn; v: case x replicate, all cases or the nine faults; on: case, or case x replicate."""
        w, on = (self.w if w is None else w)[:len(v)], on[:len(v)]
        i = on if on.ndim == 1 else self.took[:len(v)]
        w = w[i] if on.ndim == 1 else w[i] * on[i]
        with np.errstate(invalid="ignore", divide="ignore"):
            return (v[i] * w).sum(axis=0, dtype=float) / w.sum(axis=0, dtype=float)

    def coverage(self, alter):
        e, x = self.R.e, {}
        harm = self.harm & self.chosen
        sets = {"harmful": harm, "other": self.nine & ~harm, "all": self.nine, "harmful_with_hidden": self.harm, "harmful_sure": self.sure & self.chosen}
        sets |= {f"harmful_{100 * h:g}": self.chosen & self.took & (self.lost["further"] > self.most[h]) for h in e["harm_other"]}
        sets = {k: v & self.nine for k, v in sets.items()}
        again = (self.took & self.chosen)[:, None] & (self.L["further"] > self.most[e["harm"]])
        fixed = np.ones_like(self.w)
        self.cover = {}
        for key in self.S:
            for name, on in sets.items():
                self.cover[(*key, name)] = self.mean(self.S[key], on, fixed if alter == "tiles not drawn anew" else None)
                x[(*key, name)] = [on.sum(), *self.ends(self.cover[(*key, name)])]
            x[(*key, "harmful_drawn_again")] = [sets["harmful"].sum(), *self.ends(self.mean(self.S[key], sets["harmful"] if alter == "harmful cases kept" else again))]
            H, w = self.Q.H[key], self.Q.Wu.T
            x[(*key, "healthy")] = [math.nan, *self.ends((H * w).sum(axis=0) / w.sum(axis=0))]
        self.want["coverage"] = x

    def others(self, alter):
        R, e, cost = self.R, self.R.e, 100 / self.R.n["further"]
        few = lambda on: [on[self.took].sum(), self.harm[on].sum(), self.chance[on].sum(), self.sure[on].sum(),  # noqa: E731
                          (self.lost["further"][on & self.took].max(initial=-10 ** 6) * cost)]
        first, kinds, faults, rest = 100 / R.n["use"] * self.L["use"], {}, {}, {}
        kind = np.array([t[0].split(".")[-1] for t in R.tiles])[self.tile]
        for x, groups in ((faults, {f: self.fault == i for i, f in enumerate(FAULTS)}), (kinds, {k: (kind == k) & self.nine for k in KINDS})):
            for name, on in groups.items():
                x[name] = [on.sum(), *few(on), *self.ends(self.mean(first, on)), self.lead[on].mean(), self.changed["further"][on & self.took].mean() if (on & self.took).any() else math.nan,
                           *[self.S["law", "t0", sp][on[:self.m], 0].mean(dtype=float) if on[:self.m].any() else math.nan for sp in SPANS]]
        front = self.chip < e["full_chips"]
        floor = np.mean([self.lost["further"][~self.nine & (self.chip == c)].mean() for c in range(e["full_chips"])]) * cost
        for (rule, lim, sp), hidden in self.hidden.items():
            on, s = hidden & front, self.S[rule, lim, sp]
            took, over = on & self.took, self.L["further"] * cost
            rest[rule, lim, 100 * sp] = [on.sum(), *few(on), *self.ends(self.mean(over, took)), floor, *self.ends(self.mean(first[:self.m] * (1 - s), self.nine))]
        self.want |= {"faults": faults, "kinds": kinds, "rest": rest}
        x = {}
        for i, (t, c, f) in enumerate(self.keys):
            more = [self.lost["further"][i], self.changed["further"][i]] if self.took[i] else [math.nan] * 2
            x[t, c, FAULTS[f]] = [self.lost["use"][i], self.changed["use"][i], *more, self.lead[i], *[self.S[r, "t0", sp][i, 0] if f < FLOOR else math.nan for r in RULES for sp in SPANS]]
        self.want["cases"] = x
        right = {c: [v for k in R.n for v in (R.n[k], (R.look(k, c)["ref"] == R.net.y[R.images[k]]).sum())] for c in range(e["chips"])}
        self.want["accuracy"] = {c: [*v, (~self.nine & (self.chip == c)).sum(), self.floor[c], self.lost["use"][self.nine & (self.chip == c)].mean() * 100 / R.n["use"]] for c, v in right.items()}
        # claims
        V, one = self.cover, SPANS[0]
        est = {"P1": V["law", "t0", one, "harmful"] - V["constant", "t0", one, "harmful"], "P2": V["law", "matched", one, "harmful"] - V["constant", "matched", one, "harmful"],
               "P3": V["median", "matched", one, "harmful"] - V["law", "matched", one, "harmful"], "P4": V["law", "t0", one, "harmful"] - V["law", "t0", one, "other"]}
        p = {}
        for k, v in est.items():
            v = v[1:][~np.isnan(v[1:])]
            # two shares that are equal can differ in the last digit: such a replicate counts on both sides, as it should, or on one
            p[k] = [max(2 / self.B, min(1.0, 2 * min((v <= x).mean(), (v >= -x).mean()))) if len(v) else math.nan for x in (1e-8, -1e-8)]
        holm = {k: [0.0, 0.0] for k in p}
        for j in (0, 1):
            h = 0.0
            for i, k in enumerate(sorted(p, key=lambda k: p[k][j])):
                h = max(h, min(1.0, p[k][j] * (len(p) - i)))
                holm[k][j] = p[k][j] if alter == "no correction" else h
        self.want |= {"primary": {k: self.ends(v) for k, v in est.items()}, "p": {k: [p[k][0], holm[k][0]] for k in est}, "p, ties on one side": {k: [p[k][1], holm[k][1]] for k in est}}


num = lambda x: float(x) if x != "" else math.nan  # noqa: E731
WHOLE = ("on_further_images", "harmful", "harmful_by_chance", "harmful_sure", "largest_loss")
MEAN = ("mean_loss", "lo", "hi", "undefined")
GROUP = ("cases", *WHOLE, *MEAN, "mean_change_of_lead", "images_changed", "reported_law_100", "reported_law_1000")
COLUMNS = {                                                                  # table: file, key, columns, what it says
    "cases": ("cases", lambda r: (int(r["tile"]), int(r["chip"]), r["fault"]), ("loss_first", "changed_first", "loss_further", "changed_further", "change_of_lead",
              *[f"{r}_{100 * sp}" for r in RULES for sp in SPANS]), "losses, changes, change of the lead, reports with the limits of t0"),
    "accuracy": ("accuracy", lambda r: int(r["chip"]), ("first_images", "right_first", "further_images", "right_further", "floor_cases", "mean_loss_of_the_floor", "mean_loss_first"),
                 "images right without a fault, losses by the floor and by all faults"),
    "coverage": ("coverage", lambda r: (r["rule"], r["limits"], int(r["inferences"]) // 100, r["set"]), ("cases", "reported", "lo", "hi", "undefined"), "reports with their intervals"),
    "rest": ("rest", lambda r: (r["rule"], r["limits"], int(r["inferences"])), ("hidden", "hidden_" + WHOLE[0], *WHOLE[1:], *MEAN, "mean_loss_of_the_floor",
             "left_loss", "left_lo", "left_hi", "left_undefined"), "hidden cases, their losses and what is left"),
    "faults": ("faults", lambda r: r["fault"], GROUP, "every fault with the floor"), "kinds": ("kinds", lambda r: r["kind"], GROUP, "every kind of matrix"),
    "primary": ("primary", lambda r: r["id"], ("estimate", "lo", "hi", "undefined"), "claims with their intervals"), "p": ("primary", lambda r: r["id"], ("p_at_most", "p_holm"), "p values, Holm")}


def check_plan(R):
    e, cfg, e18 = R.e, R.cfg, R.e18.e
    old = R.e18.path.relative_to(REPO)
    used = {str(old / "config.json"), str(old / "partial" / "design.npz"), *[str(old / "records" / f"{c18.SETS[s]}_{b}.npz") for s in (0, 1) for b in range(len(R.net.tiles[s]))]}
    hashed = {k: v for k, v in cfg["input_sha256"].items() if not R.smoke or k in used or k.startswith("data")}                  # the code of a short run can be older
    LOG.line("A hashed inputs of config.json equal the files or a version of them in the history; records and design of E18 among them", len(hashed),
             sum(not same_version(REPO, k, v) for k, v in hashed.items()) + len(used - set(hashed)))
    if not R.smoke:
        LOG.line("A plan: seed, chips, images, thresholds, replicates; run and plan of E18", len(FULL) + len(c18.FULL) + 1, sum(e[k] != v for k, v in FULL.items())
                 + sum(e18[k] != v for k, v in c18.FULL.items()) + R.e18.smoke)
    x = [[list(r) for r in R.plan["rules"]] == [[k, *v] for k, v in RULES.items()], R.plan["faults"] == NINE, R.plan["e18"] == e18, e["chips"] <= e18["chips"]]
    LOG.line("A plan: age, batches, lead, hidden, shares, level; rules, faults, plan of the run of E18", len(ALWAYS) + len(x), sum(e[k] != v for k, v in ALWAYS.items()) + x.count(False))


def check_records(R):
    """Shapes, images, classes without a fault, whole passes."""
    e, n = R.e, len(R.tiles)
    want = {f"{k}_{c}_{i}.npz" for k in R.n for c in range(e["chips"]) for i in range(R.batches[k])}
    bad, twice, whole, labels, ref, sides, changed = len(want ^ {x.name for x in (R.path / "partial").iterdir()}), 0, [], 0, 0, 0, 0
    for k in R.n:
        for c in range(e["chips"]):
            z = R.look(k, c)
            case = z["cases"][0]
            shape = {"ref": (R.n[k],), "ref_lead": (R.n[k],), "label": (R.n[k],), "pred": (len(case), R.n[k]), "pred_lead": (len(case), R.n[k])}
            bad += sum(z[x].shape != s for x, s in shape.items()) + int(not np.isfinite(z["ref_lead"]).all()) + int(not np.isfinite(z["pred_lead"]).all())
            bad += sum(int(z[x].min(initial=0) < 0 or z[x].max(initial=0) > 99) for x in ("ref", "pred"))
            twice += sum(not np.array_equal(x, case) for x in z["cases"]) + len(case) - len({tuple(x) for x in case})
            if k == "use":
                twice += len({tuple(map(int, x)) for x in case} ^ {(t, f) for t in range(n) for f in range(FLOOR + R.floor(t, c))})
                ref += int((z["ref"] != R.e18.partial(1, c, f"pred_{R.age}")[:R.n[k]]).sum())
            labels += int((z["label"] != R.net.y[R.images[k]]).sum())
            whole += [(R.tiles[case[i, 0]][0], ok) for i, ok in z["whole"]]
            for a, b in ((z["ref"], z["ref_lead"]), (z["pred"], z["pred_lead"])):                      # 16 bits: a lead of nearly zero can become zero
                sides += int((((a == z["label"]) != (b > 0)) & (b != 0)).sum())
                changed += a.size
    LOG.line("A partial/: a file for every look, chip and batch, shapes, finite leads", len(want), bad)
    LOG.line("A the first look takes every tile, fault and chip once, and the floor; every batch the same cases", len(want), twice)
    LOG.line("A labels are those of the images: the first ones in use in E18, then those that follow in the permutation", sum(R.n.values()) * e["chips"], labels)
    LOG.line("A classes without a fault, first look: those of E18", R.n["use"] * e["chips"], ref)
    LOG.line("A a class is right where the lead is above zero", changed, sides)
    LOG.line("A one case of every batch as a whole pass: the same scores", len(whole), sum(ok != 1 for _, ok in whole) + abs(len(whole) - len(want)), f"[{len({x for x, _ in whole})} matrices]")


def check_reports(R, Q):
    """Windows of 100 with a fault, the sample, tiles weighted as in detection.csv of E18."""
    layer = [t[0] for t in R.tiles]
    w = np.array([R.net.count[n] / layer.count(n) for n in layer])
    old = {(r["rule"], r["limits"], r["fault"]): float(r["tiles"]) for r in table(R.e18.path / "detection.csv") if float(r["t_rel"]) == R.e["t"]}
    keys = [(r, a, b, f) for r in RULES for a, b in (("t0", "full"), ("matched", "matched")) for f in NINE]
    mine = [np.average(Q.S[r, a, SPANS[0]][:, 0].reshape(len(w), -1, FLOOR)[..., NINE.index(f)].mean(axis=1, dtype=float), weights=w) for r, a, _, f in keys]
    equal("C reports of the nine faults, windows of 100: detection.csv of E18", mine, [old[r, b, f] for r, _, b, f in keys], 0, 2e-5)        # a window at its limit


def check_second(R, T):
    """Which case took the second look."""
    e, a = R.e, T.lost["use"] >= R.e["second_look"] * R.n["use"] - 1e-9
    b, floor = T.lead < e["lead"], ~T.nine                                                             # all of its cases
    hidden = np.any([T.hidden["law", lim, SPANS[1]] for lim in LIMITS], axis=0) & (T.chip < e["full_chips"])
    want, edge = a | b | hidden | floor, np.abs(T.lead - e["lead"]) < 1e-9
    LOG.line("C cases of the second look: by their loss, their lead, hidden ones of the first chips, floor", int(want.sum()), int(((want != T.took) & ~edge).sum()),
             f"[{int((a & T.nine).sum())}, {int((b & T.nine).sum())}, {int(hidden.sum())}, {int(floor.sum())}; {int((hidden & ~a & ~b).sum())} only as hidden]")
    by = lambda x: ", ".join(str(int((x & (T.chip == c)).sum())) for c in range(e["chips"]))  # noqa: E731
    LOG.say(f"  harmful: {int((T.harm & T.chosen).sum())} by their loss or lead (by chip {by(T.harm & T.chosen)}), {int((T.harm & hidden & ~T.chosen).sum())} only as hidden; "
            f"expected by chance {T.chance[T.nine].sum():.2f}, share of the wrong side by the floor {', '.join(f'{x:.2f}' for x in T.share)}")


def check_tables(R, tables, names=tuple(COLUMNS)):
    """tables: a list that starts with the tables of this check; those with every limit raised and lowered are added when a value differs."""
    for name in names:
        file, key, cols, what = COLUMNS[name]
        rows, want = R.table(file), tables[0].want[name]
        k = [key(r) for r in rows]
        lost = len(set(k) ^ set(want)) + len(k) - len(set(k))
        get = lambda w: np.array([w[i] for i in k if i in want], float)  # noqa: E731,B023
        a, b = get(want), np.array([[num(r[c]) for c in cols] for i, r in zip(k, rows) if i in want])
        tol = np.array([POINTS if "loss" in c or (c in ("lo", "hi", "left_lo", "left_hi") and name in ("faults", "kinds", "rest")) else SHARES for c in cols])
        off, soft = ~((np.abs(a - b) <= tol) | (np.isnan(a) & np.isnan(b))), 0
        if off.any() and name == "p":
            soft = int((off & (b < a) & (b >= get(tables[0].want["p, ties on one side"]) - tol)).sum())
        elif off.any() and name != "accuracy":
            if len(tables) == 1:
                for x in (LIMIT, -LIMIT):
                    tables.append(Tables(R, Reports(R, x)).free())
            y = [get(t.want[name]) for t in tables]
            lo, hi = np.min(y, axis=0), np.max(y, axis=0)
            if name == "primary":                                                                      # a difference of two shares
                lo, hi = lo - (hi - lo), hi + (hi - lo)
            soft = int((off & (lo < hi) & (b >= lo - tol) & (b <= hi + tol)).sum())
        why = "replicates in which both shares are equal" if name == "p" else "a window at its limit"
        LOG.line(f"{'C' if name in ('cases', 'accuracy') else 'D'} {file}.csv: {what}", a.size, int(off.sum()) - soft + lost, f"[{soft} from {why}]" if soft else "")


# ---- planted errors ----
def plant(R, P, Q, tables):
    """Changes in memory, one at a time, and the items that find them. Wrong faults: the cases of the last block, carried through the network with the wrong
    fault and in an order of summation of their own, as another program with that error would give them."""
    network, records, tab = [P.judge], [lambda: check_records(R)], [lambda: check_tables(R, tables)]
    block = P.block.max()
    keys = [k for k in P.rows if k[5] is None and k[0] == "use" and P.block[k[3]] == block and k[4] < FLOOR]
    wrong = {k: [None, "column", *(["polarity"] if k[4] == 0 else ["bit"] if k[4] > FLOOR - 3 else [])] for k in keys}
    other, chips = {}, {}
    for at in sorted({k[:3] for k in keys}, key=lambda x: x[1]):
        if at[1] not in chips:
            chips = {at[1]: Chip(R, P.D, at[1])}
        got = P.carry(chips[at[1]], at, [(k[3], k[4], w) for k in keys if k[:3] == at for w in wrong[k]], orders=(ORDERS,))[1]
        other.update({(*at, *k): (v[0][0], v[1][0]) for k, v in got.items()})

    def looks(change):
        """Records in which the cases of the last block are those of other faults; change: key of a case -> key of the case that takes its place."""
        new = {}
        for k in keys:
            if change(k) in other:
                z = new.setdefault(k[:2], {n: v.copy() if n[:4] == "pred" else v for n, v in R.look(*k[:2]).items()})
                j, p = P.where(*k[:2])[k[3], k[4]], R.part(k[2])
                z["pred_lead"][j, p], z["pred"][j, p] = z["ref_lead"][p] + other[change(k)][0], other[change(k)][1]
        return new

    def bit(k):
        return (*k[:4], k[4] + 2, None) if 0 < k[4] < FLOOR - 2 else (*k[:5], "bit")

    def one(k, c, **new):
        z = R.look(k, c)
        return {(k, c): {**z, **{n: f(z[n].copy(), z) for n, f in new.items()}}}

    def still(x, z):
        on = z["cases"][0][:, 1] == FLOOR
        x[on] = z["ref_lead"]
        return x

    def without(k, c, drop):
        z = R.look(k, c)
        on = np.arange(len(z["cases"][0])) != drop
        return {(k, c): {**z, "cases": [x[on] for x in z["cases"]], "pred": z["pred"][on], "pred_lead": z["pred_lead"][on]}}

    def rows(alter, again=False):
        """Tables of another definition."""
        want, new = Tables(R, Reports(R, 0.0, alter) if again else Q, alter).want, {}
        for name, (file, key, cols, _) in COLUMNS.items():
            for r in new.setdefault(file, copy.deepcopy(R.table(file))):
                r.update({c: str(v) if v == v else "" for c, v in zip(cols, want[name][key(r)])})
        return new
    last, lost = R.e["chips"] - 1, dict(zip(tables[0].keys, tables[0].lost["use"]))
    alone = next(j for j, (t, f) in enumerate(R.look("further", last)["cases"][0]) if lost[int(t), last, int(f)] < R.e["second_look"] * R.e["n_first"] - 1e-9)      # taken for its lead
    for what, new, part in (
            ("none: the right faults in another order of summation", looks(lambda k: k), network),
            ("open data line: the devices of the other polarity", looks(lambda k: (*k[:5], "polarity")), network),
            ("every fault in the next column", looks(lambda k: (*k[:5], "column")), network),
            ("stuck at 0 and stuck at 1 exchanged", looks(lambda k: (*k[:4], k[4] + (1 if k[4] % 2 else -1), None) if k[4] else k), network),
            ("the next lower bit stuck", looks(bit), network),
            ("the floor without any effect", {k: v for c in range(last + 1) for k, v in one("use", c, pred_lead=still).items()}, network),
            ("second look on the images shifted by one", one("further", last, label=lambda x, z: np.roll(x, 1)), records),
            ("classes without a fault of another chip", one("use", last, ref=lambda x, z: R.look("use", 0)["ref"]), records),
            ("classes of a case taken from another one, not its leads", one("use", last, pred=lambda x, z: x[np.r_[np.argsort(-np.abs(losses(z)).sum(axis=1))[0], 1:len(x)]]), records),
            ("a case left out of the second look that lowers the lead", without("further", last, alone), [lambda: check_second(R, Tables(R, Q))]),
            ("limits of a quarter of the share", rows("limits of a quarter of the share", True), tab),
            ("limits of the sample in the replicates", rows("limits of the sample", True), tab),
            ("`matched`: the factor of the windows for the runs", rows("factor of the windows for the runs", True), tab),
            ("harmful decided on both looks together", rows("harmful on both looks"), tab),
            ("harmful_by_chance: the threshold itself counted as harmful", rows("as many as the threshold"), tab),
            ("harmful_by_chance: even sides instead of the share of the floor", rows("even sides"), tab),
            ("harmful_drawn_again: the harmful cases of the sample", rows("harmful cases kept"), tab),
            ("coverage.csv: tiles not drawn anew", rows("tiles not drawn anew"), tab),
            ("primary.csv: p values without correction", rows("no correction"), tab)):
        LOG.quiet, LOG.bad, R.new = True, [], new
        for f in part:
            f()
        R.new, LOG.quiet = {}, False
        by, none = list(dict.fromkeys(LOG.bad)), what.startswith("none")
        LOG.say(f"planted: {what:<80s} {('found by: ' if not none else 'WRONGLY FOUND by: ') + '; '.join(by) if by else 'nothing found, as it should be' if none else 'NOT FOUND'}")
        yield bool(by) != none


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--chips", type=int, default=4, help="chips on which the network runs again")
    ap.add_argument("--plant", action="store_true", help="plant errors instead of writing the result")
    a, t0 = ap.parse_args(), time.time()
    R = Run(Path(a.run).resolve())
    if not a.plant:
        LOG.file = open(R.path / "independent_check.txt", "w", encoding="utf-8")
    clock = lambda: LOG.say(f"  {time.time() - t0:.0f} s")  # noqa: E731
    # A
    check_plan(R)
    check_records(R)
    # B
    z = R.e18.design()
    P = Sample(R, {n: z[n + ".step"] for n in R.net.names}, a.chips)
    P.judge()
    clock()
    # C, D
    Q = Reports(R)
    tables = [Tables(R, Q)]
    if R.e["chips"] == R.e18.e["chips"]:
        check_reports(R, Q)
    check_second(R, tables[0])
    check_tables(R, tables)
    clock()
    bad, end = list(LOG.bad), ""
    if a.plant:
        quiet, *seen = plant(R, P, Q, tables)
        end, bad = f"; {sum(seen)} of {len(seen)} planted errors found, {'none' if quiet else 'one'} where there was none", bad + ["planted"] * (not all([quiet, *seen]))
    LOG.say(f"R3 independent check: {'FAIL' if bad else 'PASS'}{end} ({time.time() - t0:.0f} s)")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
