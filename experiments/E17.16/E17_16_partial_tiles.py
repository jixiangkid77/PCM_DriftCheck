#!/usr/bin/env python3
"""E17.16: false reports and detection on tiles with fewer than 128 rows or 128 columns, with the limits of the full tiles, and the rate of the whole networks
with them. Both networks.

Run from the project root:

    python experiments/E17.16/E17_16_partial_tiles.py              (full run)
    python experiments/E17.16/E17_16_partial_tiles.py --smoke      (pipeline check: one chip, t0 and 10^4 t0, two blocks of the transformer)
    python experiments/E17.16/E17_16_partial_tiles.py --resume results/E17.16/<runstamp>

Needs the runs named in the configuration, data/E14 and data/E18. Outputs per run: results/E17.16/<runstamp>/{config.json, tiles.csv, rates.csv, nine.csv,
primary.csv, records/*.npz}, logs/E17.16/E17.16_<runstamp>.log.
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

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS as FAULTS_15  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_4_renewal_interval as e184  # noqa: E402
from E17_16_config import E172_RUN, E176_RUN, E17_RUN, E18_RUN, FAULTS, SHARES, WIDTHS, E1716Config  # noqa: E402

EXP, C18, R, NETS = "E17.16", E18Config(), 128, ("resnet", "vit")
CORR = {a[0]: a[2] for a in ARMS}[MAIN_ARM]
_S = {}


def is_full(net, shape):
    """The tiles of the experiments before: 128 rows, and 128 columns or, in the first stage of the ResNet-18, all 64 columns of the matrix."""
    return shape[0] == R and (net == "resnet" or shape[1] == R)


def partial(net, M, m):
    """Tiles of a matrix that are not full: first row, first column, rows, columns; and the number of tiles of every shape."""
    out, count = {}, {}
    for r in range(0, M.shape[0], R):
        for c in range(0, M.shape[1], R):
            shape = min(R, M.shape[0] - r), min(R, M.shape[1] - c)
            count[shape] = count.get(shape, 0) + 1
            if not is_full(net, shape) and shape[1] % m == 0:
                out.setdefault(shape, []).append((r, c, *shape))
    return out, count


class Rows(e18.Array):
    """A tile of the transformer that has fewer rows: the others are empty and get no input."""

    def __init__(self, chip, b, e15, e14, seq):
        name, r, c, nr, nc = b
        self.chip, self.name, self.at, self.nr = chip, name, (slice(r, r + nr), slice(c, c + nc)), nr
        W = np.zeros((R, nc))
        W[:nr] = chip.D.V[name][self.at]
        e17.Array.__init__(self, W, np.ones((1, R)), chip.dev, e15, e14, E9Config(), seq)
        self.q, self.p = float(chip.D.q[name][r // R, c]), np.r_[chip.D.probe[name][self.at[0]], np.zeros(R - nr)]
        for k, v in zip(("gp", "gn", "nup", "nun"), chip.state[name]):
            self.arr[k][:nr, :nc] = v[self.at]

    def state(self, role):
        self.given = np.zeros((2, R, self.C))
        self.given[:, :self.nr] = self.chip.noise(self.name, role)[(slice(None),) + self.at]


class Side:
    """One network: its tiles that are not full, and what an array of them needs."""

    def __init__(self, net, D, plan, e, some):
        self.net, self.D, self.e, (self.e17c, self.e15, self.e14) = net, D, e, plan
        self.tiles, self.count = [], {}
        for li, n in enumerate(k for k in D.M0 if (k != "linear" if net == "resnet" else k.startswith("blocks"))):
            if some and net == "vit" and int(n.split(".")[1]) not in some:
                continue
            by, count = partial(net, D.M0[n], self.e14.m)
            part = ("layer1" if n == "conv1" else n.split(".")[0]) if net == "resnet" else e18.kind_of(n)
            for shape, k in count.items():
                self.count[n, shape] = part, k * (shape[1] // self.e14.m) * D.hw[n][0] * (D.hw[n][1] if net == "resnet" else 1)                                   # group checks per image
            for shape, v in by.items():
                pick = v if net == "resnet" else [v[int(np.random.default_rng(np.random.SeedSequence([e.seed_base, 0, li, shape[0], shape[1]])).integers(len(v)))]]
                self.tiles += [(n, *t) for t in pick]
        self.part = [("layer1" if b[0] == "conv1" else b[0].split(".")[0]) if net == "resnet" else e18.kind_of(b[0]) for b in self.tiles]
        self.shape = [f"{b[3]}x{b[4]}" for b in self.tiles]
        self.chips = [e.first_chip + d for d in range(e.chips_resnet)] if net == "resnet" else list(range(e.chips_vit))
        self.o = band.OFFSETS.index("p1") if net == "resnet" else e184.O

    def weights(self, b):
        n, r, c, nr, nc = self.tiles[b]
        W = np.zeros((R, nc))
        W[:nr] = self.D.V[n][r:r + nr, c:c + nc]
        return W

    def design_inputs(self):
        """Codes of the inputs of the calibration images, for the converter step and the probe of the arrays (E17)."""
        D, e14 = self.D, self.e14
        pos = e17.positions(D, self.tiles, (self.e.seed_base, 6), (512, 1), self.e17c.n_store)
        tap = Tap(self, pos)
        idx = D.cal[:self.e17c.n_store]
        for i in range(0, len(idx), e14.batch):
            tap.i0, tap.n = i, len(idx[i:i + e14.batch])
            net14.forward(D.x(idx[i:i + e14.batch]), D.W, D.M0, D.specs, None, 8, tap)
        return [x.astype(np.float64) for x in tap.X]

    def passes(self, c, ti, t):
        """Inputs of the tiles at the renewal and in use."""
        D, e, plan = self.D, self.e, (self.e15.n_learn + self.e15.n_test, 1)
        if self.net == "resnet":
            store, use = D.images["use"]
            chip, ps, pu = e17.Chip(D, MODELS[self.e14.model], (self.e17c.seed_base, 9, 1, c)), *[e17.positions(D, self.tiles, (e.seed_base, k, c), p, n) for k, p, n in ((4, plan, len(store)), (7, self.e15.eval_runs, len(use)))]
        else:
            store, use = D.images["use_store"], D.images["use"]
            chip, ps, pu = e18.Chip(D, MODELS[C18.model], (C18.seed_base, 9, 1, c)), *[e17.positions(D, self.tiles, (e.seed_base, k, c), p, n) for k, p, n in ((4, plan, len(store)), (7, self.e15.eval_runs, len(use)))]
        chip.at(max(t / 2.0, 1.0), 1 + 2 * ti)
        gain, out = chip.gains("probe"), []
        for idx, pos, role, age in ((store, ps, 1 + 2 * ti, None), (use, pu, 2 + 2 * ti, t)):
            if age:
                chip.at(age, role)
            tap = Tap(self, pos)
            batch = self.e14.batch if self.net == "resnet" else C18.batch
            for i in range(0, len(idx), batch):
                tap.i0, tap.n, x = i, len(idx[i:i + batch]), D.x(idx[i:i + batch])
                if self.net == "resnet":
                    chip.forward(x, gain, tap)
                else:
                    def lay(name, v):
                        tap(name, v)                                                                  # noqa: B023
                        return chip.product(name, v, gain)
                    e18.run_network(x, D.W, lay)
            out.append(tap.X)
        return chip, *out

    def array(self, b, c, chip):
        e14, e15, seq = self.e14, self.e15, np.random.SeedSequence([self.e.seed_base, 1, NETS.index(self.net), b, c])
        A = e17.Array(self.weights(b), self.Xd[b], MODELS[e14.model], e15, e14, E9Config(), seq) if self.net == "resnet" else Rows(chip, self.tiles[b], e15, e14, seq)
        seed = self.e.seed_base + NETS.index(self.net)
        return A, e142m.sites(b, c, self.tiles[b][3], A.K, A.m, dataclasses.replace(E151Config(), seed_base=seed), dataclasses.replace(E142Config(), seed_base=seed))

    def law(self, b):
        """Variance law of a tile."""
        W, seq = self.weights(b), (self.e.seed_base, 5, NETS.index(self.net), b)
        if self.net == "resnet":
            A = e17.Array(W, self.Xd[b], MODELS[self.e14.model], self.e15, self.e14, E9Config(), np.random.SeedSequence([0]))
            return band.Law(W, A.p, A.q, self.laws, self.e.t, E172Config().law_draws, self.e14, self.e15, E9Config(), seq)
        n, r, c, nr, _ = self.tiles[b]
        p = np.r_[self.D.probe[n][r:r + nr], np.zeros(R - nr)]
        return e18.Law(W, p, float(self.D.q[n][r // R, c]), self.laws, self.e.t, C18.law_draws, self.e14, self.e15, E9Config(), seq)


class Tap:
    """Input codes of the tiles at the positions pos of a set of images, empty rows at zero."""

    def __init__(self, S, pos):
        self.S, self.pos, self.i0, self.n, self.X, self.by = S, pos, 0, 0, [np.zeros((len(p), R), np.float32) for p in pos], {}
        for bi, b in enumerate(S.tiles):
            self.by.setdefault(b[0], []).append(bi)

    def __call__(self, name, v):
        S, D = self.S, self.S.D
        for bi in self.by.get(name, ()):
            p, (_, r, _, nr, _) = self.pos[bi], S.tiles[bi]
            s = np.nonzero((p[:, 0] >= self.i0) & (p[:, 0] < self.i0 + self.n))[0]
            if not s.size:
                continue
            if S.net == "vit":
                u = D.codes(name, v[p[s, 0] - self.i0, p[s, 1], r:r + nr])
            else:
                _, k, stride, pad, _, _ = D.specs[name]
                x, j = np.pad(v, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else v, np.arange(r, r + nr)
                u = D.codes(name, x[(p[s, 0] - self.i0)[:, None], (j // (k * k))[None], (p[s, 1] * stride)[:, None] + ((j // k) % k)[None], (p[s, 2] * stride)[:, None] + (j % k)[None]])
            self.X[bi][s, :nr] = u


def job(net, c, ti):
    """Every tile of a chip at one age: window sums over the width of the last renewal, healthy and with every fault; mean squares; variance of the law."""
    S, out = _S[net], {}
    t, w, n = S.e.t[ti], S.e15.window, S.e15.n_learn
    chip, Xs, Xu = S.passes(c, ti, t)
    for b in range(len(S.tiles)):
        A, fp = S.array(b, c, chip)
        A.rng = np.random.default_rng(np.random.SeedSequence([S.e.seed_base, 2, NETS.index(net), b, c, ti]))
        xs, X = Xs[b].astype(np.float64), Xu[b].astype(np.float64)
        if net == "resnet":
            k = e17.renewal(A, max(t / 2.0, 1.0), xs[:n], xs[n:], CORR)
        else:
            A.state(1 + 2 * ti)
            k = A.renew_timed(max(t / 2.0, 1.0), None, xs[n:], C18.corr)
            A.state(2 + 2 * ti)
        i = band.OI[S.o] if net == "resnet" else S.o
        s, T, g = band.shrunk(k["all"][i]), A.read(t), fp["g"]
        cs, sg, cd, ck, _ = A.healthy(X, T, False)
        out[f"healthy_{b}"] = e17.three(A.statistics(X, cs, sg, k, slice(None))[i] / s, w)[..., :2].astype(np.float32)
        F = np.zeros((math.prod(S.e15.eval_runs) // w, len(FAULTS), 2), np.float32)
        for fi, f in enumerate(FAULTS):
            X_, cg, sf = A.group(X, T, f, fp, cd, ck, None)
            F[:, fi] = e17.three(A.statistics(X_, cg, sf, k, slice(g, g + 1))[i] / s[g], w)[:, 0, :2]
        out.update({f"faulty_{b}": F, f"ms_{b}": k["all"][i], f"group_{b}": g, f"law_{b}": S.law_of[b].variance(xs, ti, True if net == "resnet" else S.o)})
    return out


def worker(arg):
    net, c, ti, run_dir = arg
    out = run_dir / "records" / f"{net}_{c}_{ti}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = job(net, c, ti)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def full_records(net, n_tiles):
    """Windows of the full tiles over the width of t0, mean squares, factor of the law, group with the fault (tiles x ages x chips ..)."""
    out, on = [], [FAULTS_15.index(f) for f in FAULTS]
    for b in range(n_tiles):
        if net == "vit":
            z = np.load(ROOT / E18_RUN / "records" / f"use_{b}.npz")
            r = {k: z[k][e184.O] for k in ("healthy", "faulty", "ms", "rho")}
            r["group"] = z["group"]
        else:
            o, Z = band.OFFSETS.index("p1"), [np.load(ROOT / x / "records" / f"tile_{b}.npz") for x in (E172_RUN, E176_RUN)]
            r = {k: np.concatenate([z[k][o] for z in Z], axis=1) for k in ("healthy", "faulty", "ms")}
            r.update(rho=np.concatenate([z["rho"][o, 1] for z in Z], axis=1), group=np.concatenate([z["group"] for z in Z]))
        r["healthy"], r["faulty"] = r["healthy"][..., :2], r["faulty"][..., on, :][..., :2]
        out.append(r)
    return out


def tables(run_dir, S, e, J, log):
    rows, V = {k: [] for k in ("tiles", "rates", "nine")}, {}
    for net, s in S.items():
        k = NETS.index(net)
        if net == "resnet":
            use, dev = J["blocks"]["use"], J["blocks"]["dev"]
            sd, su = np.array([b[0].split(".")[0] for b in dev]), np.array([b[0].split(".")[0] for b in use])
            ui, ai = e17.NAMES.index("p1_shrunk"), [a[0] for a in ARMS].index(MAIN_ARM)
            cal = [np.load(ROOT / E17_RUN / "records" / f"cal_{b}.npz")["cal"][ai, ui][..., :2] for b in range(len(dev))]
            layer = [b[0] for b in use]
            tw = np.array([J["tiles"][n] / layer.count(n) for n in layer], float)
        else:
            dev, use = s.D.tiles()
            sd, su = np.array([e18.kind_of(b[0]) for b in dev]), np.array([e18.kind_of(b[0]) for b in use])
            cal = [np.load(ROOT / E18_RUN / "records" / f"dev_{b}.npz")["healthy"][s.o, 0] for b in range(len(dev))]
            layer = [b[0] for b in use]
            tw = np.array([(s.D.M0[n].shape[0] // R) * (s.D.M0[n].shape[1] // R) / layer.count(n) for n in layer])
        parts = list(dict.fromkeys(sd))
        label = np.array([f"{p} {q}" for p, q in zip(s.part, s.shape)])
        Wd, Wf, Wp = e17.resamples(sd, e.n_boot, [e.seed_base, 11, k, 0]), e17.resamples(su, e.n_boot, [e.seed_base, 11, k, 1]), e17.resamples(label, e.n_boot, [e.seed_base, 11, k, 2])
        checks = {}
        for (n, shape), (p, v) in s.count.items():
            q = "full" if is_full(net, shape) else f"{shape[0]}x{shape[1]}"
            checks[p, q] = checks.get((p, q), 0) + v
        total = sum(checks.values())
        for (p, q), v in checks.items():
            rows["tiles"].append({"network": net, "part": p, "shape": q, "tiles_measured": int((su == p).sum() if q == "full" else (label == f"{p} {q}").sum()), "chips": 16 if net == "resnet" and q == "full" else 8 if q == "full" else len(s.chips), "share_of_the_group_checks": v / total})
        lim = {}
        for p in parts:
            at = np.nonzero(sd == p)[0]
            own = np.concatenate([np.full(cal[b][..., 0].size, b) for b in at])
            for name, a in SHARES.items():
                lim[p, name] = np.stack([e17.weighted_quantile(np.concatenate([cal[b][..., q].ravel() for b in at]), own, Wd, 1.0 - a) for q in (0, 1)], axis=1)
        full = full_records(net, len(use))
        Z = [[np.load(run_dir / "records" / f"{net}_{c}_{ti}.npz") for c in s.chips] for ti in range(len(e.t))]
        t18 = [C18.t.index(t) for t in e.t]

        def above(x, L):
            """Share of the windows above one of the two limits, per replicate."""
            u, back = np.unique(L.astype(np.float32), axis=0, return_inverse=True)
            a, b = x[..., 0].ravel(), x[..., 1].ravel()
            return np.array([((a > q[0]) | (b > q[1])).mean() for q in u])[back.ravel()]
        mean = lambda W, v, on: (W * v)[:, on].sum(axis=1) / W[:, on].sum(axis=1)  # noqa: E731
        put = lambda table, key, v, col: rows[table].append({"network": net, **key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731,B023
        for ti, t in enumerate(e.t):
            s0 = [np.stack([band.shrunk(z[f"ms_{b}"]) for z in Z[0]]) for b in range(len(s.tiles))]
            for width in WIDTHS:
                H, F, Hf, Ff = [], [], [], []
                for b in range(len(s.tiles)):
                    ms, ms0 = [np.stack([z[f"ms_{b}"] for z in Z[i]]) for i in (ti, 0)]
                    grow = np.sqrt(np.array([float(z[f"law_{b}"]) / float(y[f"law_{b}"]) for z, y in zip(Z[ti], Z[0])]))[:, None] if width == "law" else np.median(np.sqrt(ms / ms0), axis=1, keepdims=True)
                    q, g = band.shrunk(ms) / (s0[b] * grow), np.array([int(z[f"group_{b}"]) for z in Z[ti]])
                    h, f = np.stack([z[f"healthy_{b}"] for z in Z[ti]]), np.stack([z[f"faulty_{b}"] for z in Z[ti]])
                    H.append(e1710.scaled(h, np.broadcast_to(q[:, None], h.shape[:-1])))
                    F.append(e1710.scaled(f, np.broadcast_to(q[np.arange(len(g)), g][:, None, None], f.shape[:-1])))
                for r in full:
                    i = t18[ti]
                    v = 1.0 / (r["rho"][i] if width == "law" else np.median(np.sqrt(r["ms"][i] / r["ms"][0]), axis=1))
                    Hf.append(e1710.scaled(r["healthy"][i], np.broadcast_to(v[:, None, None], r["healthy"][i].shape[:-1])))
                    Ff.append(e1710.scaled(r["faulty"][i], np.broadcast_to(v[:, None, None], r["faulty"][i].shape[:-1])))
                for name in SHARES:
                    key = {"width": width, "limits": name, "t_rel": t}
                    a, b_ = [np.stack([above(x, lim[p, name]) for x, p in zip(X, P)], axis=1) for X, P in ((H, s.part), (Hf, su))]
                    n, m = [np.stack([np.mean([above(x[..., fi, :], lim[p, name]) for fi in range(len(FAULTS))], axis=0) for x, p in zip(X, P)], axis=1) for X, P in ((F, s.part), (Ff, su))]
                    rate = {(p, "full"): mean(Wf, b_, su == p) for p in parts} | {(p, q): mean(Wp, a, label == f"{p} {q}") for p, q in checks if q != "full" and (label == f"{p} {q}").any()}
                    for (p, q), v in rate.items():
                        put("rates", {**key, "part": p, "tiles": q}, v, "windows_reported")
                    for p in parts:
                        qs = [q for x, q in rate if x == p and q != "full"]
                        w = {q: checks[p, q] for q in qs + ["full"]}
                        rate[p, "all"] = sum(rate[p, q] * v for q, v in w.items()) / sum(w.values())
                        if qs:
                            put("rates", {**key, "part": p, "tiles": "all"}, rate[p, "all"], "windows_reported")
                    w = {p: sum(v for (x, _), v in checks.items() if x == p) for p in parts}
                    for q in ("full", "all"):
                        V[net, width, name, t, q] = sum(rate[p, q] * v for p, v in w.items()) / sum(w.values())
                        put("rates", {**key, "part": "network", "tiles": q}, V[net, width, name, t, q], "windows_reported")
                    V[net, width, name, t, "more"] = V[net, width, name, t, "all"] - V[net, width, name, t, "full"]
                    put("rates", {**key, "part": "network", "tiles": "all minus full"}, V[net, width, name, t, "more"], "windows_reported")
                    here = sorted(set(s.part))
                    for q, v in (("partial", mean(Wp, n, np.ones(len(label), bool))), ("full, the same parts", mean(Wf * tw, m, np.isin(su, here)))):
                        V[net, width, name, t, "nine", q] = v
                        put("nine", {**key, "tiles": q}, v, "nine_tiles")
        log.info("tables: %s", net)
    p = e.t_primary
    claims = [(f"{net}: healthy windows of the network, law, limits quarter, with all tiles minus with the full tiles", V[net, "law", "quarter", p, "more"]) for net in S]
    claims += [(f"{net}: the same with all tiles, largest over the ages, minus {e.level_kept:g}", np.max([V[net, "law", "quarter", t, "all"] for t in e.t], axis=0) - e.level_kept) for net in S]
    claims += [(f"{net}: nine faults, law, limits quarter, tiles that are not full minus the full ones of the same parts", V[net, "law", "quarter", p, "nine", "partial"] - V[net, "law", "quarter", p, "nine", "full, the same parts"]) for net in S]
    rows["primary"] = e1710.claims_table(claims, e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.16")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = dataclasses.replace(E1716Config(), **({"t": (1.0, 1e4), "chips_resnet": 1, "chips_vit": 1, "n_boot": 100} if args.smoke else {}))
    runs = [ROOT / r for r in (E17_RUN, E172_RUN, E176_RUN, E18_RUN)]
    plan3 = plan17(runs[0])
    own = ("E17.16/E17_16_partial_tiles.py", "E17.16/E17_16_config.py", "E17.16/E17_16_protocol.md", "E17.16/independent/e1716_check.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.10/E17_10_renewal_interval.py", "E18/E18_second_network.py",
           "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py", "E14.4/E14_4_costly_faults.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs] + [runs[0] / "partial" / "blocks.json"] + [p for r in runs[1:] for p in sorted((r / "records").glob("*.npz"))] + sorted((runs[0] / "records").glob("cal_*.npz"))
                           + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values():
        print("E17.16: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    J = json.loads((runs[0] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    e18._LIB = e18.compiled()
    e17c, e15, e14 = plan3
    D17, D18 = e17.Design(e17c, e14, e15), e18.Design(C18, e14, e15)
    band._D, e18._D = D17, D18
    _S.update({"resnet": Side("resnet", D17, plan3, e, None), "vit": Side("vit", D18, plan3, e, (0, 7) if args.smoke else None)})
    plan = json.loads(json.dumps({"e17_16": dataclasses.asdict(e), "e18": dataclasses.asdict(C18), "corr": CORR, "runs": [E17_RUN, E172_RUN, E176_RUN, E18_RUN], "widths": WIDTHS, "shares": SHARES, "faults": FAULTS, "tiles": {n: s.tiles for n, s in _S.items()}, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, ", ".join(f"{len(s.tiles)} tiles x {len(s.chips)} chips of the {n}" for n, s in _S.items()))
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    _S["resnet"].Xd = _S["resnet"].design_inputs()
    np.savez_compressed(run_dir / "records" / "design.npz", **{f"inputs_{b}": x.astype(np.float32) for b, x in enumerate(_S["resnet"].Xd)})
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e.t))
    for s in _S.values():
        s.laws = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
        s.law_of = [s.law(b) for b in range(len(s.tiles))]
    log.info("networks and laws ready (%.0f s)", time.perf_counter() - t0)
    pooled([(n, c, ti, run_dir) for n, s in _S.items() for c in s.chips for ti in range(len(e.t))], e, log, t0, worker)
    c = _S["resnet"].chips[0]
    a, b = job("resnet", c, 0), np.load(run_dir / "records" / f"resnet_{c}_0.npz")
    log.info("R2: one chip of the ResNet-18 at t0 computed again, every record equal: %s", all(np.array_equal(a[k], b[k]) for k in b))
    for name, rows in tables(run_dir, _S, e, J, log).items():
        for r in rows:
            if name in ("tiles", "primary") or (r["limits"] == "quarter" and r["width"] == "law" and (name == "nine" or r["part"] == "network")):
                log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
