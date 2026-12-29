#!/usr/bin/env python3
"""E18.6: inferences and verifications until a fault is found in the vision transformer, verifications without a fault, and errors that end.

Run from the project root:

    python experiments/E18.6/E18_6_time_to_find.py              (full run)
    python experiments/E18.6/E18_6_time_to_find.py --smoke      (pipeline check: every tenth tile, two chips, t0 and 10^4 t0)
    python experiments/E18.6/E18_6_time_to_find.py --resume results/E18.6/<runstamp>

Needs the run of E18 (partial/, records/) and data/E18. Outputs per run: results/E18.6/<runstamp>/{config.json, tolerances.csv, found.csv, times.csv, cost.csv,
bursts.csv, primary.csv, records/*.npz}, logs/E18.6/E18.6_<runstamp>.log.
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
import E12_2_policies as e122  # noqa: E402
import E12_4_continuous as e124  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
from E18_config import KINDS, E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_4_renewal_interval as e184  # noqa: E402
from E18_6_config import BURST_FAULTS, BURSTS, COSTLY, E17_RUN, E18_RUN, FAULTS, MAIN, POLICIES, SHARES, E186Config  # noqa: E402

EXP, C18, CENTRE = "E18.6", E18Config(), {c: e18.CENTRES.index(c) for c in ("probe", "zero")}
_D = None


# ---------------------------------------------------------------------------
# one array
# ---------------------------------------------------------------------------

class Tile:
    """A tile of a chip with the output of every column of a group under a fault, and the recomputation from the stored weights."""

    def __init__(self, si, bi, b, c, e15, e14):
        self.b, self.e15 = b, e15
        self.P = np.load(ROOT / E18_RUN / "partial" / f"{'use' if si else 'dev'}_{c}.npz")
        self.chip = e18.Chip(_D, MODELS[C18.model], (C18.seed_base, 9, si, c), b[0])
        self.A = A = e18.Array(self.chip, b, e15, e14, E9Config(), np.random.SeedSequence([C18.seed_base, 8, si, bi, c, 0]))
        self.fp = e142m.sites(bi, c, A.R, A.K, A.m, *[dataclasses.replace(k(), seed_base=C18.seed_base) for k in (E151Config, E142Config)])
        W = _D.V[b[0]][A.at].astype(np.float64) * (1.0 - e14.g_min)
        self.W = np.concatenate([W, A.lam * W.reshape(A.R, A.K, A.m).sum(axis=2)], axis=1)            # products that the columns stand for
        self.seq, self.bi = (C18.seed_base, 8, si, bi, c), bi

    def errors(self, X, cd, ck, cols=slice(None)):
        """Outputs with the factor of the matrix minus the recomputed products."""
        return self.kappa * np.concatenate([cd * self.A.q, ck * (self.A.q * self.A.stp)], axis=1)[:, cols] - X @ self.W[:, cols]

    def renew(self, ti, t):
        """The renewal before the age t: centre, mean squares, factor of the matrix and errors of the test inferences."""
        A, states, read = self.A, [], self.A.read
        A.rng = np.random.default_rng(np.random.SeedSequence([*self.seq, 1 + ti]))
        self.kappa = float(self.P[f"gain_{ti}"][list(_D.V).index(self.b[0])])
        Xt = self.P[f"store_{ti}_{self.bi}"][self.e15.n_learn:] / 127.0
        A.state(1 + 2 * ti)
        A.read = lambda age: states.append(read(age)) or states[-1]
        k = A.renew_timed(max(t / 2.0, 1.0), None, Xt, C18.corr)
        A.read = read
        _, _, cd, ck, _ = A.healthy(Xt, states[1], False)
        e2 = (self.errors(Xt, cd, ck) ** 2).mean(axis=0)
        k["e"] = np.sqrt(0.5 * (e2 + np.r_[np.full(A.C, e2[:A.C].mean()), np.full(A.K, e2[A.C:].mean())]))      # half its own, half that of its kind of column (E12.2)
        return k

    def use(self, ti, t):
        X = self.P[f"use_{ti}_{self.bi}"] / 127.0
        self.A.state(2 + 2 * ti)
        S = self.A.read(t)
        return X, S, *self.A.healthy(X, S, False)[2:4]

    def group(self, X, S, f, cd, ck):
        """Output codes of the group of the fault f: 16 data columns and the checksum column."""
        A, fp, g, m = self.A, self.fp, self.fp["g"], self.A.m
        cg, kg, j = cd[:, g * m:(g + 1) * m].copy(), ck[:, g].copy(), fp["j1"]
        if f.startswith("flip_"):
            u = (cg[:, j].astype(np.int64) & 255) ^ (1 << int(f[-1]))
            cg[:, j] = np.where(u > 127, u - 256, u)
        elif f.startswith("adc_"):
            cg[:, j] = e141.stuck_code(cg[:, j], *map(int, f.split("_")[1:]))
        else:
            col = g * m + j if f == "data_line_open" else A.C + g
            y = X @ (S["Rp"] - S["Rn"])[:, col]
            if f == "checksum_device_stuck":
                y += X[:, fp["i1"]] * (float(net14.far(A.arr["gt_p"][fp["i1"], col], A.g_min)) - S["Rp"][fp["i1"], col])
            else:                                                                                     # the devices of one polarity no longer count
                y -= X @ (S["Rp"][:, col] if fp["pol"] == 0 else -S["Rn"][:, col])
            if col < A.C:
                cg[:, j] = e141.codes(y[:, None], A.q, A.e.adc_bits_data)[:, 0]
            else:
                kg = e141.codes(y[:, None], A.q * A.stp, A.e.adc_bits_ck)[:, 0]
        return cg, kg[:, None]

    def residual(self, X, cg, kg, P):
        """Checksum minus group sum, for the centre at the last probe read and at zero."""
        r = kg * (self.A.q * self.A.stp) - self.A.lam * self.A.q * cg.reshape(len(cg), -1, self.A.m).sum(axis=2)
        return {"zero": r, "probe": r - e18.factor(X, self.A.p, CENTRE["probe"])[:, None] * P}


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def dev_job(bi, b, e15, e14):
    """Development arrays at t0: window statistics over the width, and the errors of a verification."""
    w, cal, many = e15.window, {c: [] for c in CENTRE}, []
    for c in range(C18.dev_chips):
        T = Tile(0, bi, b, c, e15, e14)
        k = T.renew(0, 1.0)
        X, S, cd, ck = T.use(0, 1.0)
        for name, u in T.residual(X, cd, ck, k["P"]).items():
            cal[name].append(e17.three(u / band.shrunk(k["all"][CENTRE[name]]), w).astype(np.float32))
        E2 = (T.errors(X, cd, ck) / k["e"]) ** 2
        E2 = np.sqrt(E2.reshape(-1, E186Config().n_verify, E2.shape[1]).mean(axis=1))
        many.append(np.maximum(E2[:, :T.A.C].reshape(len(E2), T.A.K, -1).max(axis=2), E2[:, T.A.C:]).ravel())
    return {**{f"cal_{n}": np.stack(v) for n, v in cal.items()}, "many": np.concatenate(many).astype(np.float32)}


def tile_job(bi, b, e, e15, e14, lim, tol):
    """Reports and failed verifications of the healthy groups; per fault the inferences from its onset to the first report and to the end of the first
    verification that fails, and the verifications up to then; per error that ends whether a verification failed that began while it lasted."""
    old, w, N, K, kind = np.load(ROOT / E18_RUN / "records" / f"use_{bi}.npz"), e15.window, math.prod(e15.eval_runs), b[3] // e14.m, e18.kind_of(b[0])
    nT, nP, nv = len(e.t), len(POLICIES), e.n_verify
    rec = {"reports": np.zeros((nT, e.chips, nP, K), np.int32), "failed": np.zeros((nT, e.chips, nP, K), np.int32), "burst": np.zeros((nT, e.chips, len(BURST_FAULTS), len(BURSTS), 8, nP), bool), "same": np.zeros(4)}
    rec.update({k: np.full((nT, e.chips, len(FAULTS), nP), -1, np.int32) for k in ("first", "caught", "verified")})
    for c in range(e.chips):
        T, s0, ms0 = Tile(1, bi, b, c, e15, e14), None, None
        g, m, A = T.fp["g"], e14.m, T.A
        onset = int(np.random.default_rng(np.random.SeedSequence([e.seed_base, 4, bi, c])).integers(0, 1000))
        r = np.random.default_rng(np.random.SeedSequence([e.seed_base, 5, bi, c]))
        starts = np.stack([r.integers(0, 1000 - n + 1, 8) for n in BURSTS]) + 1000 * np.arange(8)
        for t in C18.t if set(e.t) == set(C18.t) else (1.0, *[t for t in e.t if t != 1.0]):
            i18 = C18.t.index(t)
            k = T.renew(i18, t)
            X, S, cd, ck = T.use(i18, t)
            if s0 is None:
                s0, ms0 = {n: band.shrunk(k["all"][i]) for n, i in CENTRE.items()}, k["all"][CENTRE["probe"]].copy()
            if t not in e.t:
                continue
            ti = e.t.index(t)
            ip = CENTRE["probe"]
            growth = {"t0": 1.0, "law": float(old["rho"][ip, i18, c]), "median": float(np.median(np.sqrt(k["all"][ip] / ms0)))}
            cols = lambda gg: np.r_[gg * m:(gg + 1) * m, A.C + gg]  # noqa: E731
            h, hE = T.residual(X, cd, ck, k["P"]), T.errors(X, cd, ck) ** 2
            own = e17.three(h["probe"] / s0["probe"], w)[..., :2]
            rec["same"][0] = max(rec["same"][0], float(np.abs(own.astype(np.float32) - old["healthy"][ip, i18, c]).max()))

            def follow(u, E2, gg):
                """Per policy, in the order in which the verifications end: inference of the report, whether the verification fails, inferences that it takes."""
                ch, out = e124.Checks(E2, k["e"][cols(gg)]), []
                bad1 = (np.sqrt(E2) > tol[kind] * k["e"][cols(gg)]).any(axis=1)
                for centre, width, share, n, equal in POLICIES.values():
                    v, L = u[centre] / (s0[centre][gg] * growth[width]), lim[kind][centre, share]
                    f = lim[kind]["factor", centre, t] if equal else 1.0
                    a = e122.first_reports(v[:, None], (L[0] * f, L[1] * f * f), w)
                    a = a[a >= 0]
                    one = np.nonzero(np.abs(v) > L[2])[0] if n == 3 else np.zeros(0, int)
                    y = np.r_[ch.fail(a, nv, tol[kind]) if len(a) else np.zeros(0, bool), bad1[one]]
                    a, wait = np.r_[a, one].astype(int), np.r_[np.full(len(a), nv), np.zeros(len(one), int)]
                    o = np.argsort(a + wait, kind="stable")
                    out.append((a[o], y[o], wait[o]))
                return out
            for gg in range(K):
                for p, (a, y, _) in enumerate(follow({n: v[:, gg] for n, v in h.items()}, hE[:, cols(gg)], gg)):
                    rec["reports"][ti, c, p, gg], rec["failed"][ti, c, p, gg] = len(a), y.sum()
            for f in FAULTS + BURST_FAULTS:
                cg, kg = T.group(X, S, f, cd, ck)
                v, E2 = T.residual(X, cg, kg, k["P"][g:g + 1]), (T.kappa * np.concatenate([cg * A.q, kg * (A.q * A.stp)], axis=1) - X @ T.W[:, cols(g)]) ** 2
                if f in BURST_FAULTS:
                    for li, n in enumerate(BURSTS):
                        on = np.zeros(N, bool)
                        for a0 in starts[li]:
                            on[a0:a0 + n] = True
                        for p, (a, y, _) in enumerate(follow({q: np.where(on, v[q][:, 0], h[q][:, g]) for q in v}, np.where(on[:, None], E2, hE[:, cols(g)]), g)):
                            rec["burst"][ti, c, BURST_FAULTS.index(f), li, :, p] = [((a[y] >= a0) & (a[y] < a0 + n)).any() for a0 in starts[li]]
                    continue
                fi, on = FAULTS.index(f), np.arange(N) >= onset
                if f in e18.FAULTS:                                                                   # the same windows in the record of E18
                    x = e17.three(v["probe"] / s0["probe"][g], w)[:, 0, :2].astype(np.float32)
                    rec["same"][1] = max(rec["same"][1], float(np.abs(x - old["faulty"][ip, i18, c][:, e18.FAULTS.index(f)]).max()))
                for p, (a, y, wait) in enumerate(follow({q: np.where(on, v[q][:, 0], h[q][:, g]) for q in v}, np.where(on[:, None], E2, hE[:, cols(g)]), g)):
                    new = a >= onset
                    a, y, end = a[new], y[new], (a + wait)[new] - onset
                    if len(a):
                        rec["first"][ti, c, fi, p] = a.min() - onset
                    if y.any():
                        rec["caught"][ti, c, fi, p] = end[y][0]
                    last = end[y][0] if y.any() and end[y][0] <= e.horizon[-1] else None
                    rec["verified"][ti, c, fi, p] = (end <= e.horizon[-1]).sum() if last is None else int(np.nonzero(y)[0][0]) + 1
    return rec


def worker(arg):
    kind, i, run_dir = arg[0], arg[1], arg[-1]
    out = run_dir / "records" / f"{kind}_{i}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    rec = (dev_job if kind == "dev" else tile_job)(*arg[1:-1])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# limits and tables
# ---------------------------------------------------------------------------

def limits_and_tolerances(run_dir, dev, use, e, log):
    """Per kind of matrix: limits per centre and share, factors at equal rates, tolerance of a verification."""
    sd, su, lim, tol, rows = np.array([e18.kind_of(b[0]) for b in dev]), np.array([e18.kind_of(b[0]) for b in use]), {}, {}, []
    R = [np.load(run_dir / "records" / f"dev_{b}.npz") for b in range(len(dev))]
    off = max(float(np.abs(R[b][f"cal_{n}"][..., :2] - np.load(ROOT / E18_RUN / "records" / f"dev_{b}.npz")["healthy"][i, 0]).max()) for b in range(len(dev)) for n, i in CENTRE.items())
    log.info("R0: windows of the development arrays against E18, largest difference %.1e", off)
    top = lambda x, a: float(np.quantile(x, 1.0 - a, method="inverted_cdf"))  # noqa: E731
    for s in KINDS:
        ids = np.nonzero(sd == s)[0]
        lim[s] = {(n, share): tuple(top(np.concatenate([R[b][f"cal_{n}"][..., q].ravel() for b in ids]), a) for q, a in enumerate(shares)) for n in CENTRE for share, shares in SHARES.items()}
        tol[s] = top(np.concatenate([R[b]["many"] for b in ids]), e.alpha_verify)
        Z = [np.load(ROOT / E18_RUN / "records" / f"use_{b}.npz") for b in np.nonzero(su == s)[0]]
        for n, i in CENTRE.items():
            L = lim[s][n, "full"]
            for t in e.t:
                ti = C18.t.index(t)
                q = [np.ones(len(z["rho"][i, ti])) if n == "zero" else 1.0 / z["rho"][i, ti] for z in Z]
                level = np.concatenate([np.maximum(z["healthy"][i, ti][..., 0] * v[:, None, None] / L[0], np.sqrt(z["healthy"][i, ti][..., 1] * (v * v)[:, None, None] / L[1])).ravel() for z, v in zip(Z, q)])
                lim[s]["factor", n, t] = top(level, e.alpha_equal)
        rows.append({"kind": s, "verification": tol[s], **{f"{n}_{share}_{q}": lim[s][n, share][i] for n in CENTRE for share in SHARES for i, q in enumerate(("running_sum", "squares", "one"))},
                     **{f"factor_{n}_{t:g}": lim[s]["factor", n, t] for n in CENTRE for t in e.t}})
    net14.write_csv(run_dir / "tolerances.csv", rows)
    return lim, tol


def tables(run_dir, dev, use, ids, e, e14):
    T = e184.Tables(_D, dev, use, e, e14)
    su, W, tw, stages = T.su[ids], e17.resamples(T.su[ids], e.n_boot, [e.seed_base, 11, 1]), T.tile_w[ids], [k for k in T.stages if k in set(T.su[ids])]
    sw = np.array([T.stage_w[T.stages.index(k)] for k in stages])
    sw = sw / sw.sum()
    Z = [np.load(run_dir / "records" / f"tile_{b}.npz") for b in ids]
    w, names = W * tw, list(POLICIES)
    rows, V = {k: [] for k in ("found", "times", "cost", "bursts")}, {}
    put = lambda name, v: dict(zip((name, "lo", "hi"), e17.interval(v[np.isfinite(v)], e.level)))  # noqa: E731
    over = lambda x: (w * x).sum(axis=1) / w.sum(axis=1)  # noqa: E731   x: per tile
    by_kind = lambda x: np.stack([(W * x)[:, su == k].sum(axis=1) / W[:, su == k].sum(axis=1) for k in stages], axis=1) @ sw  # noqa: E731
    sets = {**{f: [FAULTS.index(f)] for f in FAULTS}, "costly": [FAULTS.index(f) for f in COSTLY], "nine": [FAULTS.index(f) for f in FAULTS if not f.startswith("checksum")]}
    for ti, t in enumerate(e.t):
        for p, name in enumerate(names):
            key = {"policy": name, "t_rel": t}
            for col, k in (("verifications", "reports"), ("failed", "failed")):
                V[name, t, col] = by_kind(np.array([z[k][ti, :, p].mean() for z in Z]) / 8.0)        # per group and 1000 inferences
            rows["cost"].append({**key, **put("verifications", V[name, t, "verifications"]), **{f"failed{s}": v for s, v in zip(("", "_lo", "_hi"), put("x", V[name, t, "failed"]).values())}})
            for f, ix in sets.items():
                c = [z["caught"][ti][:, ix, p] for z in Z]
                for h in e.horizon:
                    V[name, t, f, h] = over(np.array([((x >= 0) & (x <= h)).mean() for x in c]))
                    rows["found"].append({**key, "fault": f, "within": h, **put("caught", V[name, t, f, h])})
                if len(ix) == 1:
                    x = np.where(np.array(c)[..., 0] < 0, 10 ** 6, np.array(c)[..., 0])
                    own, r = np.repeat(np.arange(len(ids)), x.shape[1]), {**key, "fault": f}
                    for q in e.quantiles:
                        v = [e17.weighted_quantile(x.ravel(), own, w[i:i + 1], q)[0] for i in range(len(w))]
                        r.update({f"q{q:g}{s}": int(a) if a <= e.horizon[-1] else -1 for s, a in zip(("", "_lo", "_hi"), (v[0], *np.quantile(v[1:], [(1 - e.level) / 2, (1 + e.level) / 2], method="nearest")))})
                    ok = np.array([(a[..., 0] >= 0) & (a[..., 0] <= e.horizon[-1]) for a in c])
                    n = np.array([z["verified"][ti][:, ix[0], p] for z in Z])
                    rows["times"].append({**r, "verifications_up_to_the_catch": float((tw[:, None] * n * ok).sum() / max((tw[:, None] * ok).sum(), 1e-12))})
            for bi, f in enumerate(BURST_FAULTS):
                for li, n in enumerate(BURSTS):
                    V[name, t, f, "burst", n] = over(np.array([z["burst"][ti, :, bi, li, :, p].mean() for z in Z]))
                    rows["bursts"].append({**key, "error": f, "inferences": n, **put("caught", V[name, t, f, "burst", n])})
    P, most = e.t_primary, np.max([V[MAIN, t, "verifications"] for t in e.t], axis=0)
    claims = [("costly caught within 1000 inferences, law_equal minus constant_equal", V["law_equal", P, "costly", 1000] - V["constant_equal", P, "costly", 1000]),
              ("nine faults caught within 1000 inferences, law_equal minus constant_equal", V["law_equal", P, "nine", 1000] - V["constant_equal", P, "nine", 1000]),
              (f"verifications without a fault per group and 1000 inferences, {MAIN}, largest over the ages, minus 0.1", most - 0.1),
              (f"costly caught within 1000 inferences, {MAIN} minus law", V[MAIN, P, "costly", 1000] - V["law", P, "costly", 1000])]
    ps = [e17.p_value(np.round(v, 12)) for _, v in claims]
    rows["primary"] = [{"id": f"P{i + 1}", "claim": c, **put("estimate", v), "p_at_most": x, "p_holm": y} for i, ((c, v), x, y) in enumerate(zip(claims, ps, net14.holm(ps)))]
    for k, v in rows.items():
        net14.write_csv(run_dir / f"{k}.csv", v)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E18.6")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run18 = dataclasses.replace(E186Config(), **({"chips": 2, "t": (1.0, 1e4), "n_boot": 100} if args.smoke else {})), ROOT / E18_RUN
    _, e15, e14 = plan17(ROOT / E17_RUN)
    own = ("E18.6/E18_6_time_to_find.py", "E18.6/E18_6_config.py", "E18.6/E18_6_protocol.md", "E18.6/independent/e186_check.py", "E12.2/E12_2_policies.py", "E12.4/E12_4_continuous.py", "E17.2/E17_2_band_width.py", "E17.7/E17_7_tile_median.py",
           "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py", "E14.4/E14_4_costly_faults.py")
    h0 = net14.file_hashes(base_inputs(own) + [ROOT / E17_RUN / "config.json", run18 / "config.json"] + [run18 / "partial" / f"{k}_{c}.npz" for k, n in (("use", e.chips), ("dev", C18.dev_chips)) for c in range(n)]
                           + sorted((run18 / "records").glob("*.npz")) + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    if None in h0.values():
        print("E18.6: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e18_6": dataclasses.asdict(e), "e18": dataclasses.asdict(C18), "runs": [E17_RUN, E18_RUN], "policies": POLICIES, "shares": SHARES, "faults": FAULTS, "costly": COSTLY, "burst_faults": BURST_FAULTS, "bursts": BURSTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(e.t)} ages, {len(POLICIES)} policies, {e.chips} chips")
    if run_dir is None:
        return 1
    global _D
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    e18._LIB = e18.compiled()
    _D = e18._D = e18.Design(C18, e14, e15)
    dev, use = _D.tiles()
    ids = [b for b in range(len(use)) if not args.smoke or b % 10 == 0]
    log.info("network ready: %d development tiles, %d tiles (%.0f s)", len(dev), len(ids), time.perf_counter() - t0)
    pooled([("dev", b, dev[b], e15, e14, run_dir) for b in range(len(dev))], e, log, t0, worker)
    lim, tol = limits_and_tolerances(run_dir, dev, use, e, log)
    pooled([("tile", b, use[b], e, e15, e14, lim, tol, run_dir) for b in ids], e, log, t0, worker)
    same = np.max([np.load(run_dir / "records" / f"tile_{b}.npz")["same"] for b in ids], axis=0)
    log.info("R0: windows against E18, largest difference: healthy %.1e, with a fault %.1e", *same[:2])
    a, b = tile_job(ids[0], use[ids[0]], e, e15, e14, lim, tol), np.load(run_dir / "records" / f"tile_{ids[0]}.npz")
    log.info("R2: the first tile computed again, every record equal: %s", all(np.array_equal(a[k], b[k]) for k in b))
    for name, rows in tables(run_dir, dev, use, ids, e, e14).items():
        for r in rows if name in ("cost", "primary") else [r for r in rows if r["t_rel"] == e.t_primary and r.get("fault") in ("costly", "nine") and r.get("within") == 1000]:
            log.info("%s", ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
