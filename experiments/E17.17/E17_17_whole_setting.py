#!/usr/bin/env python3
"""E17.17: false reports and detection with the recommended setting as a whole, on new chips and images, every shape of tile, both networks, just after a
renewal, in the middle of the interval and just before the next one.

Run from the project root:

    python experiments/E17.17/E17_17_whole_setting.py              (full run)
    python experiments/E17.17/E17_17_whole_setting.py --smoke      (pipeline check: one chip, two renewals, two blocks of the transformer)
    python experiments/E17.17/E17_17_whole_setting.py --resume results/E17.17/<runstamp>

Needs the runs named in the configuration, data/E14 and data/E18. Outputs per run: results/E17.17/<runstamp>/{config.json, tiles.csv, rates.csv, kept.csv,
nine.csv, detection.csv, check.csv, first_layer.csv, chips.csv, accuracy.csv, primary.csv, records/*.npz}, logs/E17.17/E17.17_<runstamp>.log.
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
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import FAULTS as FAULTS_15  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_10_renewal_interval as e1710  # noqa: E402
import E17_14_between_renewals as e1714  # noqa: E402
import E17_15_test_inferences as e1715  # noqa: E402
import E17_16_partial_tiles as e1716  # noqa: E402
from E17_16_config import E1716Config  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
from E17_17_config import E1715_RUN, E17_RUN, E186_RUN, E18_RUN, FAULTS, FIRST, N_CONSTANT, N_TEST, POLICIES, POSITIONS, RENEWALS, SHARES, E1717Config  # noqa: E402

EXP, C18, R, NETS = "E17.17", E18Config(), 128, ("resnet", "vit")
CORR = {a[0]: a[2] for a in ARMS}[MAIN_ARM]
AGES = [1.0] + [2.0 * r for r in RENEWALS]
NI = e1715.NUMBERS.index(N_TEST)
_S = {}


class Side(e1716.Side):
    """One network: every shape of tile, new full tiles where a matrix has some left."""

    def __init__(self, net, D, plan, e, old, some):
        super().__init__(net, D, plan, dataclasses.replace(E1716Config(), seed_base=e.seed_base, chips_vit=1), some)
        self.e, new, self.tiles_of = e, [], {}
        dev, use = [set(tuple(b) for b in v) for v in old]
        for li, n in enumerate(k for k in D.M0 if (k not in ("linear", FIRST) if net == "resnet" else k.startswith("blocks"))):
            if some and net == "vit" and int(n.split(".")[1]) not in some:
                continue
            M = D.M0[n]
            full = [(n, r * R, c, min(R, M.shape[1] - c)) for r in range(M.shape[0] // R) for c in range(0, M.shape[1], R) if e1716.is_full(net, (R, min(R, M.shape[1] - c)))]
            k = min(len(full), e.per_matrix_resnet if net == "resnet" else e.per_matrix_vit)
            left = [[b for b in full if b not in dev | use], [b for b in full if b not in dev], full]
            pool = next(v for v in left if len(v) >= k)
            pick = np.random.default_rng(np.random.SeedSequence([e.seed_base, 0, li])).permutation(len(pool))[:k]
            new += [(n, pool[i][1], pool[i][2], R, pool[i][3]) for i in sorted(pick)]
        self.tiles = new + self.tiles
        self.part = [("layer1" if b[0] == FIRST else b[0].split(".")[0]) if net == "resnet" else e18.kind_of(b[0]) for b in self.tiles]
        self.shape = ["full" if e1716.is_full(net, b[3:]) else f"{b[3]}x{b[4]}" for b in self.tiles]
        layer = [(b[0], s) for b, s in zip(self.tiles, self.shape)]
        for (n, shape), (_, v) in self.count.items():
            self.tiles_of[n, "full" if e1716.is_full(net, shape) else f"{shape[0]}x{shape[1]}"] = v
        per = {n: D.hw[n][0] * (D.hw[n][1] if net == "resnet" else 1) for n, _ in layer}
        self.weight = np.array([self.tiles_of[x] / (self.tiles[b][4] // self.e14.m) / per[x[0]] / layer.count(x) for b, x in enumerate(layer)])                     # tiles of the network per tile measured
        first = e.first_chip_resnet if net == "resnet" else e.first_chip_vit
        self.chips = [first + d for d in range(e.chips_resnet if net == "resnet" else e.chips_vit)]
        self.more = [self.chips[-1] + 1 + d for d in range(e.chips_first)] if net == "resnet" else []
        self.at_first = [b for b, x in enumerate(self.tiles) if x[0] == FIRST]
        self.p, self.z = (band.OI[band.OFFSETS.index("p1")], band.OI[band.OFFSETS.index("none")]) if net == "resnet" else (e18.CENTRES.index("probe"), e18.CENTRES.index("zero"))

    def images(self):
        """Images that no earlier run used: stored ones for the renewals, and those in use."""
        D, e = self.D, self.e
        if self.net == "resnet":
            n = len(D.T["y"])
            p = np.random.default_rng(np.random.SeedSequence([self.e14.seed_base, 1])).permutation(n)[e.first_image_resnet:]
            return p[:self.e17c.n_store], p[self.e17c.n_store:]
        p = np.random.default_rng(np.random.SeedSequence([C18.seed_base, 0])).permutation(len(D.y))[e.first_image_vit:]
        return p[:C18.n_store], p[C18.n_store:C18.n_store + C18.n_use]

    def passes(self, c, i, r):
        """Inputs of the tiles at the renewal and at every position after it; images classified right. The further chips of the first layer need no pass."""
        D, e, plan, (store, use) = self.D, self.e, (self.e15.n_learn + self.e15.n_test, 1), self.images()
        ps, pu = [e17.positions(D, self.tiles, (e.seed_base, k, c), p, n) for k, p, n in ((4, plan, len(store)), (7, self.e15.eval_runs, len(use)))]
        alone, net, right, out = c in self.more, self.net == "resnet", [], []
        chip = None if alone else (e17.Chip(D, MODELS[self.e14.model], (self.e17c.seed_base, 9, 1, c)) if net else e18.Chip(D, MODELS[C18.model], (C18.seed_base, 9, 1, c)))
        if not alone:
            chip.at(r, 1 + 2 * i)
            gain = chip.gains("probe")
        for idx, pos, p in [(store, ps, None)] + [(use, pu, p) for p in POSITIONS]:
            if p and not alone:
                chip.at(r * p, 2 + 2 * i)
            tap, batch, ok = e1716.Tap(self, pos), self.e14.batch if net else C18.batch, 0
            for a in range(0, len(idx), batch):
                tap.i0, tap.n, x = a, len(idx[a:a + batch]), D.x(idx[a:a + batch])
                if alone:
                    tap(FIRST, x)
                    continue
                if net:
                    y = chip.forward(x, gain, tap)
                else:
                    def lay(name, v):
                        tap(name, v)                                                                  # noqa: B023
                        return chip.product(name, v, gain)
                    y = e18.run_network(x, D.W, lay)
                ok += int((np.asarray(y).argmax(axis=1) == (D.T["y"] if net else D.y)[idx[a:a + batch]]).sum())
            out.append(tap.X)
            right.append(ok)
        return chip, out[0], out[1:], np.array(right[1:])

    def law(self, b):
        """Variance law of a tile, with the spread of the probe between the renewals and the ends of their intervals."""
        W, seq, e9 = self.weights(b), (self.e.seed_base, 5, NETS.index(self.net), b), E9Config()
        if self.net == "resnet":
            A = e17.Array(W, self.Xd[b], MODELS[self.e14.model], self.e15, self.e14, e9, np.random.SeedSequence([0]))
            L = e1714.LawR(W, A.p, A.q, self.laws, AGES, E172Config().law_draws, self.e14, self.e15, e9, seq)
        else:
            n, r, c, nr, _ = self.tiles[b]
            L = e1714.LawV(W, np.r_[self.D.probe[n][r:r + nr], np.zeros(R - nr)], float(self.D.q[n][r // R, c]), self.laws, AGES, C18.law_draws, self.e14, self.e15, e9, seq)
        L.spread = [L.since(0, 1.0, 1.0)] + [L.since(i, 2.0 * r, r) for i, r in enumerate(RENEWALS)]
        del L.arrays
        return L

    def renew(self, A, i, r, Xs):
        """The renewal at the age r, with its two read states."""
        states, read, n = [], A.read, self.e15.n_learn
        A.read = lambda age: states.append(read(age)) or states[-1]
        if self.net == "resnet":
            k = e17.renewal(A, r, Xs[:n], Xs[n:], CORR)
        else:
            A.state(1 + 2 * i)
            k = A.renew_timed(r, None, Xs[n:], C18.corr)
        A.read = read
        return k, states

    def factor(self, X, A):
        return X.sum(axis=1) / A.p.sum() if self.net == "resnet" else e18.factor(X, A.p, self.p)


def job(net, c, i):
    """Every tile of a chip after one renewal. Windows are over the width of this renewal, healthy and with every fault that comes after it."""
    S, r, out = _S[net], RENEWALS[i], {}
    w, n = S.e15.window, S.e15.n_learn
    chip, Xs, Xu, right = S.passes(c, i, r)
    nw = math.prod(S.e15.eval_runs) // w
    for b in S.at_first if c in S.more else range(len(S.tiles)):
        A, fp = S.array(b, c, chip)
        W = np.asarray(S.weights(b), np.float64) * (1.0 - S.e14.g_min)
        A.exact = np.concatenate([W, A.lam * W.reshape(R, A.K, A.m).sum(axis=2)], axis=1)
        A.rng = np.random.default_rng(np.random.SeedSequence([S.e.seed_base, 2, NETS.index(net), b, c, i]))
        xs, g = Xs[b].astype(np.float64), fp["g"]
        k, states = S.renew(A, i, r, xs)
        test = e1715.tested(S, A, k, states, xs[n:], fp)
        ms, mz, L, X32 = test["ms"][NI], k["all"][S.z], S.law_of[b], xs[n:n + N_TEST]
        s, sz, state = band.shrunk(ms), band.shrunk(mz), A.rng.bit_generator.state
        H, Hz = np.zeros((len(POSITIONS), nw, A.K, 3), np.float32), np.zeros((len(POSITIONS), nw, A.K, 2), np.float32)
        F, Fz = np.zeros((len(POSITIONS), nw, len(FAULTS), 3), np.float32), np.zeros((len(POSITIONS), nw, len(FAULTS), 2), np.float32)
        for pi, p in enumerate(POSITIONS):
            A.rng.bit_generator.state = state
            if net == "vit":
                A.state(2 + 2 * i)
            X, T = Xu[pi][b].astype(np.float64), A.read(r * p)
            cs, sg, cd, ck, _ = A.healthy(X, T, False)
            v = A.statistics(X, cs, sg, k, slice(None))
            H[pi], Hz[pi] = e17.three(v[S.p] / s, w), e17.three(v[S.z] / sz, w)[..., :2]
            for fi, f in enumerate(FAULTS):
                X_, cg, sf = A.group(X, T, f, fp, cd, ck, None)
                v = A.statistics(X_, cg, sf, k, slice(g, g + 1))
                F[pi, :, fi], Fz[pi, :, fi] = e17.three(v[S.p] / s[g], w)[:, 0], e17.three(v[S.z] / sz[g], w)[:, 0, :2]
        out.update({f"healthy_{b}": H, f"zero_{b}": Hz, f"faulty_{b}": F, f"faulty_zero_{b}": Fz, f"ms_{b}": ms, f"ms_zero_{b}": mz, f"group_{b}": g, f"level_{b}": test["level"][NI], f"level_f_{b}": test["level_f"][NI],
                    f"law_{b}": np.array([L.mean_square(x, 2.0 * r, L.spread[1 + i]) for x in (X32, xs)]), f"law_t0_{b}": np.array([L.mean_square(x, 1.0, L.spread[0]) for x in (X32, xs)])})
    return {**out, "right": right}


def worker(arg):
    net, c, i, run_dir = arg
    out = run_dir / "records" / f"{net}_{c}_{i}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = job(net, c, i)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def development(net, s, J):
    """Windows of the development arrays at t0 over the widths of the policies: centre of the probe with N_TEST test inferences, centre zero with N_CONSTANT; and the
    errors of their columns."""
    dev = J["blocks"]["dev"] if net == "resnet" else s.D.tiles()[0]
    ui, ai, out = [e17.NAMES.index(x) for x in ("p1_shrunk", "none_shrunk")], [a[0] for a in ARMS].index(MAIN_ARM), []
    for b in range(len(dev)):
        y = np.load(ROOT / E1715_RUN / "records" / f"{net}_dev_{b}.npz")
        q = band.shrunk(y["ms"][0, :, e1715.NUMBERS.index(N_CONSTANT)]) / band.shrunk(y["ms"][0, :, NI])                                                          # chips x groups
        if net == "resnet":
            x, z = np.load(ROOT / E17_RUN / "records" / f"cal_{b}.npz")["cal"][ai][ui]
        else:
            r = np.load(ROOT / E186_RUN / "records" / f"dev_{b}.npz")
            x, z = r["cal_probe"], r["cal_zero"]
        out.append({"part": dev[b][0].split(".")[0] if net == "resnet" else e18.kind_of(dev[b][0]), "probe": x.astype(np.float32) * np.stack([q, q * q, q], axis=-1)[:, None].astype(np.float32),
                    "zero": z.astype(np.float32)[..., :2], "level": y["level"][0, :, NI]})
    return out


def smallest(values, own, W, q):
    """e17.weighted_quantile with an allowance for the rounding of the summed weights: the share can fall on a window exactly."""
    o = np.argsort(values, kind="stable")
    v, w, out = values[o], own[o], np.empty(len(W))
    for r, x in enumerate(W):
        c = np.cumsum(x[w])
        out[r] = v[np.searchsorted(c, (q - 1e-9) * c[-1], side="left")]
    return out


def tables(run_dir, S, e, J, log):
    rows, V = {k: [] for k in ("tiles", "rates", "kept", "nine", "detection", "check", "first_layer", "chips", "accuracy")}, {}
    ages = [(i, pi, r * p) for i, r in enumerate(RENEWALS) for pi, p in enumerate(POSITIONS)]
    for net, s in S.items():
        k, dev = NETS.index(net), development(net, s, J)
        sd, part, shape = np.array([d["part"] for d in dev]), np.array(s.part), np.array(s.shape)
        parts, label = [p for p in dict.fromkeys(sd) if p in set(s.part)], np.array([f"{p} {q}" for p, q in zip(part, shape)])
        nt, nc = len(s.tiles), len(s.chips)
        Wd, Wt = e17.resamples(sd, e.n_boot, [e.seed_base, 11, k, 0]), e17.resamples(label, e.n_boot, [e.seed_base, 11, k, 1])
        Wc = e17.resamples(np.zeros(nc), e.n_boot, [e.seed_base, 11, k, 2])
        checks = {}
        for (n, sh), (p, v) in s.count.items():
            q = "full" if e1716.is_full(net, sh) else f"{sh[0]}x{sh[1]}"
            checks[f"{p} {q}"] = checks.get(f"{p} {q}", 0) + v
        checks = {x: v for x, v in checks.items() if x in set(label)}
        om = np.array([checks[x] / (label == x).sum() for x in label]) / sum(checks.values())           # share of the group checks per tile measured
        for x, v in checks.items():
            rows["tiles"].append({"network": net, "part": x.split()[0], "shape": x.split()[1], "tiles_measured": int((label == x).sum()), "chips": nc, "share_of_the_group_checks": v / sum(checks.values())})

        def limit(name, col, a, p):
            at = np.nonzero(sd == p)[0]                                                                # noqa: B023
            x, own = np.concatenate([dev[b][name][..., col].ravel() for b in at]), np.concatenate([np.full(dev[b][name][..., col].size, b) for b in at])               # noqa: B023
            return e17.weighted_quantile(x, own, Wd, 1.0 - a)                                          # noqa: B023
        lim = {(name, sh, p): np.stack([limit(name, q, a, p) for q, a in enumerate(v[:3 if name == "probe" else 2])], axis=1).astype(np.float32) for name in ("probe", "zero") for sh, v in SHARES.items() for p in parts}
        tol = {}
        for p in parts:
            at = np.nonzero(sd == p)[0]
            tol[p] = e17.weighted_quantile(np.concatenate([dev[b]["level"].ravel() for b in at]), np.concatenate([np.full(dev[b]["level"].size, b) for b in at]), Wd, 1.0 - e.alpha_check)
        Z = [[np.load(run_dir / "records" / f"{net}_{c}_{i}.npz") for c in s.chips + s.more] for i in range(len(RENEWALS))]

        def over(policy, b, i, c):
            """Width of the records over the width in use, for every group; the groups of the array."""
            z, y = Z[i][c], Z[0][c]                                                                    # noqa: B023
            if policy == "constant":
                return band.shrunk(z[f"ms_zero_{b}"]) / band.shrunk(y[f"ms_zero_{b}"])
            grow = 1.0
            if policy == "median" or (policy == "recommended" and b in s.at_first):                    # noqa: B023
                grow = np.median(np.sqrt(z[f"ms_{b}"] / y[f"ms_{b}"]))
            elif policy == "recommended":
                grow = math.sqrt(z[f"law_{b}"][0] / y[f"law_t0_{b}"][0])
            return band.shrunk(z[f"ms_{b}"]) / (band.shrunk(y[f"ms_{b}"]) * grow)

        def windows(policy, b, i, pi, cs):
            """Healthy windows and windows with every fault over the width in use: chips x windows x groups or faults x statistics."""
            h, f = ("zero", "faulty_zero") if policy == "constant" else ("healthy", "faulty")
            H, F = [], []
            for c in cs:
                q, z = over(policy, b, i, c).astype(np.float32), Z[i][c]                               # noqa: B023
                m = np.stack([q, q * q, q], axis=-1)[:, :2 if policy == "constant" else 3]
                H.append(z[f"{h}_{b}"][pi] * m)
                F.append(z[f"{f}_{b}"][pi] * m[int(z[f"group_{b}"])])
            return np.stack(H), np.stack(F)

        def above(x, L):
            """Share of the windows above a limit, replicates x chips (x faults)."""
            u, back = np.unique(L, axis=0, return_inverse=True)
            sure = (x > u.max(axis=0)).any(axis=-1)
            at = np.nonzero((x > u.min(axis=0)).any(axis=-1) & ~sure)                                  # windows for which it depends on the replicate
            n = sure.sum(axis=1)
            cell = np.ravel_multi_index((at[0],) + at[2:], n.shape)
            hit = np.zeros((len(u), n.size))
            for j in range(0, len(u), 64):
                h = (x[at][None] > u[j:j + 64, None]).any(axis=-1)
                hit[j:j + 64] = [np.bincount(cell, v, n.size) for v in h]
            return ((n.ravel() + hit) / x.shape[1]).reshape((len(u),) + n.shape)[back.ravel()]

        def mean(a, w, on=slice(None)):
            """Mean over tiles and chips; a: tiles x replicates x chips."""
            v = Wt[:, on].T[..., None] * Wc[None] * np.asarray(w)[on][:, None, None]                   # noqa: B023
            return (v * a[on]).sum(axis=(0, 2)) / v.sum(axis=(0, 2))
        put = lambda table, key, v, col: rows[table].append({"network": net, **key, **dict(zip((col, "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731,B023
        # the tiles of a label drawn anew keep the group checks of the label
        rate_of = lambda a, on: sum(mean(a, np.ones(nt), label == x) * checks[x] for x in on) / sum(checks[x] for x in on)  # noqa: E731,B023
        for i, pi, t in ages:
            for policy in POLICIES:
                three = policy != "constant"
                settings = [(sh, n) for sh in SHARES for n in ((2, 3) if three else (2,))]
                A = {x: np.zeros((nt, e.n_boot + 1, nc)) for x in settings}
                B = {x: np.zeros((nt, e.n_boot + 1, nc, len(FAULTS))) for x in settings + ["matched"]}
                levels, keep, name = {p: [] for p in parts}, {}, "probe" if three else "zero"
                for b in range(nt):
                    H, F = windows(policy, b, i, pi, range(nc))
                    p = part[b]
                    for sh, n in settings:
                        L = lim[name, sh, p][:, :n]
                        A[sh, n][b], B[sh, n][b] = above(H.reshape(nc, -1, H.shape[-1])[..., :n], L), above(F[..., :n], L)
                    L0 = lim[name, "full", p][0]
                    lv = lambda x: np.maximum(x[..., 0] / L0[0], np.sqrt(x[..., 1] / L0[1]))  # noqa: E731,B023
                    levels[p].append((b, lv(H).reshape(nc, -1)))
                    keep[b] = lv(F)
                for p in parts:
                    x = np.concatenate([v.ravel() for _, v in levels[p]])
                    own = np.concatenate([np.repeat(np.arange(nc) + nc * j, v.shape[1]) for j, (_, v) in enumerate(levels[p])])
                    ids = [b for b, _ in levels[p]]
                    size = np.array([v.shape[1] for _, v in levels[p]])
                    W = ((Wt[:, ids] * (om[ids] / size))[:, :, None] * Wc[:, None]).reshape(e.n_boot + 1, -1)
                    f = smallest(x, own, W, 1.0 - e.alpha_window)
                    for b in ids:
                        B["matched"][b] = above(keep[b][..., None], f[:, None])
                key0 = {"policy": policy, "renewal": RENEWALS[i], "t_rel": t}
                for x, a in A.items():
                    key = {**key0, "limits": x[0], "sums_and_single": x[1]}
                    for p in parts:
                        for q in dict.fromkeys(shape[part == p]):
                            put("rates", {**key, "part": p, "tiles": q}, rate_of(a, [f"{p} {q}"]), "windows_reported")
                        put("rates", {**key, "part": p, "tiles": "all"}, rate_of(a, [y for y in checks if y.split()[0] == p]), "windows_reported")
                    for q, on in (("full", [y for y in checks if y.endswith("full")]), ("all", list(checks))):
                        V[net, policy, x, t, q] = rate_of(a, on)
                        put("rates", {**key, "part": "network", "tiles": q}, V[net, policy, x, t, q], "windows_reported")
                    if x[0] == "quarter":
                        for c in range(nc):
                            rows["chips"].append({"network": net, **key, "chip": s.chips[c], "windows_reported": float((a[:, 0, c] * om).sum() / om.sum())})
                for x, a in B.items():
                    key = {**key0, "limits": x if x == "matched" else x[0], "sums_and_single": 2 if x == "matched" else x[1]}
                    D = [mean(a[..., fi], s.weight) for fi in range(len(FAULTS))]
                    for f, v in zip(FAULTS, D):
                        put("detection", {**key, "fault": f}, v, "windows_reported")
                    V[net, policy, x, t, "nine"] = np.mean(D, axis=0)
                    put("nine", key, V[net, policy, x, t, "nine"], "windows_reported")
            log.info("tables: %s, age %g", net, t)
        for policy in POLICIES:
            for x in [(sh, n) for sh in SHARES for n in ((2, 3) if policy != "constant" else (2,))]:
                v = np.stack([V[net, policy, x, t, "all"] for *_, t in ages])
                V[net, policy, x, "largest"] = v.max(axis=0)
                m, lo, hi = e17.interval(v.max(axis=0), e.level)
                rows["kept"].append({"network": net, "policy": policy, "limits": x[0], "sums_and_single": x[1], "ages": len(ages), "largest_rate": m, "lo": lo, "hi": hi, "at_t_rel": ages[int(v[:, 0].argmax())][2],
                                     "largest_is": "kept" if hi <= e.level_kept else "exceeded" if lo > e.level_kept else "open"})
        # the test inferences of a renewal against their products
        for i, r in enumerate(RENEWALS):
            h, f = np.zeros((nt, e.n_boot + 1, nc)), np.zeros((nt, e.n_boot + 1, nc, len(FAULTS_15)))
            for b in range(nt):
                for c in range(nc):
                    h[b, :, c] = (Z[i][c][f"level_{b}"][None] > tol[part[b]][:, None]).mean(axis=1)
                    f[b, :, c] = Z[i][c][f"level_f_{b}"][None] > tol[part[b]][:, None]
            for q, on in (("full", [y for y in checks if y.endswith("full")]), ("all", list(checks))):
                put("check", {"renewal": r, "groups": "healthy", "tiles": q}, rate_of(h, on), "failed")
            D = {x: mean(f[..., j], s.weight) for j, x in enumerate(FAULTS_15)}
            for x, v in D.items():
                put("check", {"renewal": r, "groups": x, "tiles": "all"}, v, "failed")
            V[net, "check", r] = np.mean([D[x] for x in FAULTS], axis=0)
            put("check", {"renewal": r, "groups": "nine", "tiles": "all"}, V[net, "check", r], "failed")
            part_only = mean(np.stack([f[..., FAULTS_15.index(x)] for x in FAULTS]).mean(axis=0), np.ones(nt), shape != "full") if (shape != "full").any() else None
            if part_only is not None:
                put("check", {"renewal": r, "groups": "nine", "tiles": "not full"}, part_only, "failed")
        # the first layer on all its chips
        if net == "resnet" and s.at_first:
            b, cs = s.at_first[0], range(len(s.chips + s.more))
            Wf = e17.resamples(np.zeros(len(cs)), e.n_boot, [e.seed_base, 11, k, 3])
            for policy in ("recommended", "fixed", "constant"):
                for x in [(sh, n) for sh in SHARES for n in ((2, 3) if policy != "constant" else (2,))]:
                    vs = []
                    for i, pi, t in ages:
                        H, _ = windows(policy, b, i, pi, cs)
                        a = above(H.reshape(len(cs), -1, H.shape[-1])[..., :x[1]], lim["zero" if policy == "constant" else "probe", x[0], "layer1"][:, :x[1]])
                        vs.append((a * Wf).sum(axis=1) / Wf.sum(axis=1))
                        put("first_layer", {"policy": policy, "limits": x[0], "sums_and_single": x[1], "renewal": RENEWALS[i], "t_rel": t, "chips": len(cs)}, vs[-1], "windows_reported")
                    V["first", policy, x] = np.max(vs, axis=0)
                    put("first_layer", {"policy": policy, "limits": x[0], "sums_and_single": x[1], "renewal": "", "t_rel": "largest", "chips": len(cs)}, V["first", policy, x], "windows_reported")
        n_use = len(s.images()[1])
        for i, pi, t in ages:
            v = np.array([Z[i][c]["right"][pi] for c in range(nc)]) / n_use
            rows["accuracy"].append({"network": net, "renewal": RENEWALS[i], "t_rel": t, "images": n_use, "accuracy": float(v.mean()), "lowest_chip": float(v.min()), "highest_chip": float(v.max())})
        off = [abs(math.sqrt(Z[i][c][f"law_{b}"][0] / Z[0][c][f"law_t0_{b}"][0]) / math.sqrt(Z[i][c][f"law_{b}"][1] / Z[0][c][f"law_t0_{b}"][1]) - 1.0) for i in range(len(RENEWALS)) for c in range(nc) for b in range(nt)]
        log.info("%s: factor of the law from %d test inferences against all stored inputs: median difference %.2g, largest %.2g", net, N_TEST, float(np.median(off)), max(off))
    q2, p = ("quarter", 2), e.t_primary
    claims = [(f"{net}: largest rate of healthy windows of the network over all ages, recommended, limits quarter, minus {e.level_kept:g}", V[net, "recommended", q2, "largest"] - e.level_kept) for net in S]
    claims += [(f"{net}: nine faults at 1 % of the healthy windows, 10^4 t0, recommended minus constant", V[net, "recommended", "matched", p, "nine"] - V[net, "constant", "matched", p, "nine"]) for net in S]
    claims += [(f"{net}: nine faults present at the renewal at 5 x 10^3 t0 found by the comparison of its {N_TEST} test inferences, minus {e.claim:g}", V[net, "check", RENEWALS[1]] - e.claim) for net in S]
    if "resnet" in S:
        claims.append((f"resnet: largest rate over all ages, constant, limits quarter, minus {e.level_kept:g}", V["resnet", "constant", q2, "largest"] - e.level_kept))
        claims.append((f"resnet: first layer, largest rate over all ages, recommended, limits quarter, minus {e.level_kept:g}", V["first", "recommended", q2] - e.level_kept))
    rows["primary"] = e1710.claims_table(claims, e)
    for name, x in rows.items():
        net14.write_csv(run_dir / f"{name}.csv", x)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.17")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    global RENEWALS, AGES
    e = dataclasses.replace(E1717Config(), **({"chips_resnet": 1, "chips_vit": 1, "chips_first": 2, "n_boot": 50} if args.smoke else {}))
    if args.smoke:
        RENEWALS = RENEWALS[:2]
        AGES = [1.0] + [2.0 * r for r in RENEWALS]
    runs = [ROOT / r for r in (E17_RUN, E18_RUN, E186_RUN, E1715_RUN)]
    plan3 = plan17(runs[0])
    own = ("E17.17/E17_17_whole_setting.py", "E17.17/E17_17_config.py", "E17.17/E17_17_protocol.md", "E17.17/independent/e1717_check.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.10/E17_10_renewal_interval.py",
           "E17.14/E17_14_between_renewals.py", "E17.14/E17_14_config.py", "E17.15/E17_15_test_inferences.py", "E17.15/E17_15_config.py", "E17.16/E17_16_partial_tiles.py", "E17.16/E17_16_config.py", "E18/E18_second_network.py", "E18/E18_config.py",
           "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py", "E14.4/E14_4_costly_faults.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in runs] + [runs[0] / "partial" / "blocks.json"] + sorted((runs[0] / "records").glob("cal_*.npz")) + sorted((runs[2] / "records").glob("dev_*.npz"))
                           + sorted((runs[3] / "records").glob("*_dev_*.npz")) + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values():
        print("E17.17: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    J = json.loads((runs[0] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    e18._LIB = e18.compiled()
    e17c, e15, e14 = plan3
    D17, D18 = e17.Design(e17c, e14, e15), e18.Design(C18, e14, e15)
    band._D, e18._D = D17, D18
    _S.update({"resnet": Side("resnet", D17, plan3, e, (J["blocks"]["dev"], J["blocks"]["use"]), None), "vit": Side("vit", D18, plan3, e, D18.tiles(), (0, 7) if args.smoke else None)})
    plan = json.loads(json.dumps({"e17_17": dataclasses.asdict(e), "e18": dataclasses.asdict(C18), "corr": CORR, "runs": [E17_RUN, E18_RUN, E186_RUN, E1715_RUN], "renewals": RENEWALS, "positions": POSITIONS, "policies": POLICIES, "shares": SHARES,
                                  "test_inferences": [N_TEST, N_CONSTANT], "faults": FAULTS, "tiles": {n: s.tiles for n, s in _S.items()}, "smoke": args.smoke}))
    if args.workers:
        e = dataclasses.replace(e, workers=args.workers)
    run_dir, log = start(EXP, args, plan, h0, e, ", ".join(f"{len(s.tiles)} tiles x {len(s.chips)} chips of the {n}" for n, s in _S.items()))
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    _S["resnet"].Xd = _S["resnet"].design_inputs()
    np.savez_compressed(run_dir / "records" / "design.npz", **{f"inputs_{b}": x.astype(np.float32) for b, x in enumerate(_S["resnet"].Xd)})
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(AGES))
    for n, s in _S.items():
        s.laws = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
        s.law_of = [s.law(b) for b in range(len(s.tiles))]
        log.info("%s: %d images stored, %d in use; laws ready (%.0f s)", n, *[len(x) for x in s.images()], time.perf_counter() - t0)
    pooled([(n, c, i, run_dir) for n, s in _S.items() for i in range(len(RENEWALS)) for c in s.chips] + [("resnet", c, i, run_dir) for c in _S["resnet"].more for i in range(len(RENEWALS))], e, log, t0, worker)
    s = _S["resnet"]
    X = s.passes(s.chips[0], 0, 1.0)[1:3]
    s.more.append(s.chips[0])                                                                          # the same chip as one of the further ones
    Y = s.passes(s.chips[0], 0, 1.0)[1:3]
    s.more.pop()
    b = s.at_first[0]
    log.info("R1: inputs of the first layer without a pass through the chip equal those of a pass: %s", np.array_equal(X[0][b], Y[0][b]) and all(np.array_equal(x[b], y[b]) for x, y in zip(X[1], Y[1])))
    c = s.more[0]
    a, z = job("resnet", c, 1), np.load(run_dir / "records" / f"resnet_{c}_1.npz")
    c = _S["vit"].chips[0]
    v, y = job("vit", c, 1), np.load(run_dir / "records" / f"vit_{c}_1.npz")
    log.info("R2: a further chip of the first layer and a chip of the transformer computed again, every record equal: %s", all(np.array_equal(a[k], z[k]) for k in z) and all(np.array_equal(v[k], y[k]) for k in y))
    for name, x in tables(run_dir, _S, e, J, log).items():
        for r in x:
            if name in ("tiles", "kept", "accuracy", "primary") or (name == "first_layer" and r["t_rel"] == "largest") or (name == "check" and r["groups"] in ("healthy", "nine")):
                log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
