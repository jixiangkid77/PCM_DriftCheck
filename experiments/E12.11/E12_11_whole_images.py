#!/usr/bin/env python3
"""E12.11: whole images without a fault, every tile watched on every inference: reports, verifications that fail and groups declared faulty, both networks.

Run from the project root:

    python experiments/E12.11/E12_11_whole_images.py              (full run)
    python experiments/E12.11/E12_11_whole_images.py --smoke      (pipeline check: one chip, 10^6 t0, 120 images, one tile per stage and every tenth of the transformer)
    python experiments/E12.11/E12_11_whole_images.py --resume results/E12.11/<runstamp>

Needs the runs named in the configuration, and data/E14 and data/E18. Outputs per run: results/E12.11/<runstamp>/{config.json, tolerances.csv, images.csv,
shares.csv, declared.csv, primary.csv, records/*.npz}, logs/E12.11/E12.11_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import chi2  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
import E12_2_policies as e122  # noqa: E402
import E12_3_confirmation as e123  # noqa: E402
from E12_4_config import E124Config  # noqa: E402
import E12_4_continuous as e124  # noqa: E402
import E12_6_schedule as e126  # noqa: E402
import E12_7_law_width as e127  # noqa: E402
import E12_9_more_arrays as e129  # noqa: E402
import E12_10_fixed_width as e1210  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_9_more_arrays as e179  # noqa: E402
from E18_config import E18Config  # noqa: E402
import E18_second_network as e18  # noqa: E402
import E18_4_renewal_interval as e184  # noqa: E402
from E18_6_config import POLICIES as POLICIES_18  # noqa: E402
import E18_6_time_to_find as e186  # noqa: E402
from E12_11_config import COUNTS, E127_RUN, E129_RUN, E176_RUN, E186_RUN, E18_RUN, MAIN, POLICIES, E1211Config  # noqa: E402

EXP, C18, C4, OP = "E12.11", E18Config(), E124Config(), e1210.OP
AGES = C18.t                                                                  # numbers of the read states: those of E12.4 go on with 10^6 t0
_S = {}


# ---------------------------------------------------------------------------
# reports and checks of one group
# ---------------------------------------------------------------------------

def reports(z, E2, ref, L, tol, w, e):
    """Inferences of the reports of the window sums and of single inferences, and whether the first verification fails; Checks for the further ones."""
    ch = e124.Checks(E2, ref)
    a = e122.first_reports(z[:len(z) // w * w, None], L[:2], w)
    a, one = a[a >= 0], np.nonzero(np.abs(z) > L[2])[0]
    y = np.r_[ch.fail(a, e.n_verify, tol["many"]) if len(a) else np.zeros(0, bool), (np.sqrt(E2[one]) > tol["one"] * ref).any(axis=1)]
    return np.r_[a, one].astype(int), np.arange(len(a) + len(one)) < len(a), y, ch


def count(z, E2, ref, L, tol, bad, w, e):
    """Counts of the configuration per policy. bad: the group fails on the stored inferences in the present read state."""
    a, sums, y, ch = reports(z, E2, ref, L, tol, w, e)
    last, short = len(z) - e.delay - e.n_verify - 1, np.zeros(len(a), bool)
    ok = y & (a < last)
    short[ok] = ch.fail(a[ok] + e.delay, e.n_verify, tol["many"])
    out, kept = np.zeros((len(POLICIES), len(COUNTS)), np.int64), a <= last
    for p, on in enumerate((kept & sums, kept)):
        out[p] = max(last + 1, 0), on.sum(), (on & y).sum(), (on & short).sum(), (on & y & bad).sum(), (on & short & bad).sum()
    return out


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def resnet_job(c, t, seg, n):
    """Part seg of the images of chip c at age t, n of them: E12.9's whole images with the renewals and read states of E12.4."""
    S = _S["resnet"]
    e, D, e17c, e15, e14, ids, w = S["e"], S["D"], S["e17c"], S["e15"], S["e14"], S["ids"], S["e15"].window
    a0 = C4.first_image + (c * C4.images + seg * C4.images // C4.segments) % C4.pool
    images = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 1])).permutation(len(D.T["y"]))[a0:a0 + n]
    i17, i, chip, blocks = e17c.t.index(t), AGES.index(t), e17.Chip(D, MODELS[e14.model], (e17c.seed_base, 9, 1, c)), [S["use"][b] for b in ids]
    chip.at(max(t / 2.0, 1.0), 1 + 2 * i17)
    gain = chip.gains("probe")
    chip.at(t, 2 + 2 * i17)
    X, _ = e17.run_images(D, images, blocks, e124.every_position(D, blocks, n), chip, gain)
    out, stored = np.zeros((len(ids), len(POLICIES), 8, len(COUNTS)), np.int64), np.zeros((len(ids), 8), bool)
    keep = {f"inputs_{ids[-1]}": X[-1].copy()} if (c, seg) == (0, 0) else {}
    for j, (bi, b) in enumerate(zip(ids, blocks)):
        x, X[j], part, A = X[j], None, S["part"][bi], e124.array(b, bi, c, 1, e17c, e15, e14, S["view"])

        def renewal(q):
            A.rng = np.random.default_rng(np.random.SeedSequence([C4.seed_base, 3, bi, c, q]))
            return A.renewed(max(AGES[q] / 2.0, 1.0), *e123.codes(S["view"], "use", c, bi, "store", e17c.t.index(AGES[q]), e15.n_learn))
        s0, k = e123.spread_of(renewal(0), "p1"), renewal(i)
        A.rng = np.random.default_rng(np.random.SeedSequence([C4.seed_base, 4, bi, c, i, seg]))
        R = A.read(t)
        u, E2 = e124.stream(A, x, R, k, w)
        stored[j, :A.K] = e124.stored(A, e123.codes(S["view"], "use", c, bi, "store", i17, e15.n_learn)[1], R, k) > S["tol"][part]["stored"]
        ratio = (e123.spread_of(k, "p1") / (s0 * e127.law_factor(S["law"], bi, c, t))).astype(np.float32)
        for g in range(A.K):
            cols = e122.cols(A, g)
            out[j, :, g] = count(u[:, g] * ratio[g], E2[:, cols], k["e"][cols], S["lim"][part], S["tol"][part], stored[j, g], w, e)
    return {"counts": out, "stored": stored, **keep}


def stored_errors(T, k, R, i):
    """Per group the largest root mean square error of a column in the 256 stored inferences in the read state R over its value at the renewal."""
    X = T.P[f"store_{i}_{T.bi}"][T.e15.n_learn:] / 127.0
    e2 = np.sqrt((T.errors(X, *T.A.healthy(X, R, False)[2:4]) ** 2).mean(axis=0)) / k["e"]
    return np.maximum(e2[:T.A.C].reshape(T.A.K, T.A.m).max(axis=1), e2[T.A.C:])


class Watched:
    """A tile of the transformer on a chip after its renewals at t0 and before the age t."""

    def __init__(self, bi, c, t):
        S = _S["vit"]
        self.S, self.i, self.t, self.part, self.T = S, AGES.index(t), t, S["part"][bi], e1210.Tile(1, bi, S["use"][bi], c, S["e15"], S["e14"])
        s0 = band.shrunk(self.T.renew(0, 1.0)["all"][OP])
        self.k, self.width = self.T.renew(self.i, t), s0 * float(np.load(ROOT / E18_RUN / "records" / f"use_{bi}.npz")["rho"][OP, self.i, c])

    def stream(self, X, cd, ck):
        """Per group the statistic over the width, the squared errors of its columns and their errors at the renewal."""
        T = self.T
        z, E2 = T.residual(X, cd, ck, self.k["P"])["probe"] / self.width, T.errors(X, cd, ck) ** 2
        for g in range(T.A.K):
            cols = np.r_[g * T.A.m:(g + 1) * T.A.m, T.A.C + g]
            yield g, z[:, g], E2[:, cols], self.k["e"][cols]


def vit_job(c, ti):
    """Every part of the images of chip c at one age."""
    S = _S["vit"]
    e, D, ids, blocks = S["e"], S["D"], S["ids"], [S["use"][b] for b in S["ids"]]
    t, n, chip = S["ages"][ti], e.images // e.segments, e18.Chip(D, MODELS[C18.model], (C18.seed_base, 9, 1, c))
    i, perm, tiles = AGES.index(t), np.random.default_rng(np.random.SeedSequence([C18.seed_base, 0])).permutation(len(D.y)), [Watched(b, c, t) for b in ids]
    out, stored, right, keep = np.zeros((e.segments, len(ids), len(POLICIES), 8, len(COUNTS)), np.int64), np.zeros((e.segments, len(ids), 8), bool), np.zeros(e.segments, np.int64), {}
    chip.at(max(t / 2.0, 1.0), 1 + 2 * i)
    gain = chip.gains("probe")
    for seg in range(e.segments):
        role, a0 = 100 + 4 * i + seg, e.first_image + (c * e.images + seg * n) % e.pool
        chip.at(t, role)
        X, y = e18.run_images(D, perm[a0:a0 + n], blocks, e124.every_position(D, blocks, n), chip, gain)
        right[seg] = (y == D.y[perm[a0:a0 + n]]).sum()
        if (c, seg, t) == (0, 0, e.t_primary):
            keep = {f"inputs_{ids[j]}": X[j] for j in (0, -1)}
        for j, (bi, O) in enumerate(zip(ids, tiles)):
            A, x = O.T.A, X[j] / 127.0
            A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 4, bi, c, i, seg]))
            A.state(role)
            R = A.read(t)
            stored[seg, j, :A.K] = stored_errors(O.T, O.k, R, i) > S["tol"][O.part]["stored"]
            for g, z, E2, ref in O.stream(x, *A.healthy(x, R, False)[2:4]):
                out[seg, j, :, g] = count(z, E2, ref, S["lim"][O.part], S["tol"][O.part], stored[seg, j, g], S["e15"].window, e)
    return {"counts": out, "stored": stored, "right": right, **keep}


def dev_job(bi):
    """Transformer, development arrays: errors in the stored inferences in read states after a renewal (ages x chips x states x groups)."""
    S = _S["vit"]
    out = np.zeros((len(S["ages"]), S["e"].dev_chips, S["e"].dev_states, S["dev"][bi][3] // S["e14"].m))
    for ti, c, q, T, k, R in e1210.dev_states(S, bi):
        out[ti, c, q] = stored_errors(T, k, R, AGES.index(S["ages"][ti]))
    return {"stored": out}


def worker(arg):
    kind, what, run_dir = arg
    out = run_dir / "records" / f"{kind}_{'_'.join(map(str, what))}.npz"
    if out.exists():
        return out.stem, 0.0
    t0, S = time.perf_counter(), _S["resnet"]
    rec = dev_job(*what) if kind == "dev" else vit_job(*what) if kind == "vit" else resnet_job(what[0], S["ages"][what[1]], what[2], S["e"].images // S["e"].segments)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def rate(x, w, level):
    """Sum of w times a Poisson mean from the counts x, with the interval of E12.4's bound and its counterpart below."""
    y, v = float((w * x).sum()), float((w * w * x).sum())
    return y, float(v / (2.0 * y) * chi2.ppf((1 - level) / 2, 2.0 * y * y / v)) if y else 0.0, float(e124.upper(x, w, (1 + level) / 2))


def rate_p(x, w, bound):
    """Two-sided p of the bound: the share at which the interval of rate() ends at it."""
    y, v, m = float((w * x).sum()), float((w * w * x).sum()), float(w.max())
    below = chi2.sf(2.0 * (y + m) * bound / (v + m * m), 2.0 * (y + m) ** 2 / (v + m * m))
    above = chi2.cdf(2.0 * y * bound / v, 2.0 * y * y / v) if y else 1.0
    return float(min(1.0, 2.0 * min(below, above)))


def collect(run_dir, S):
    """(policy, age) -> counts (chips x parts x tiles x groups x counts) and checks on the stored inferences; those of the earlier ages of the ResNet-18, from E12.9, have
    three limits and four counts only."""
    out, e = {}, S["e"]
    for ti, t in enumerate(S["ages"]):
        if S["net"] == "vit":
            Z = [np.load(run_dir / "records" / f"vit_{c}_{ti}.npz") for c in range(S["chips"])]
            C, F = np.stack([z["counts"] for z in Z]), np.stack([z["stored"] for z in Z])
        else:
            Z = [[np.load(run_dir / "records" / f"resnet_{c}_{ti}_{s}.npz") for s in range(e.segments)] for c in range(S["chips"])]
            C, F = (np.stack([np.stack([z[k] for z in v]) for v in Z]) for k in ("counts", "stored"))
        out.update({(p, t): (C[:, :, :, i], F) for i, p in enumerate(POLICIES)})
    for ti, t in enumerate(S.get("earlier", ())):
        x = np.stack([np.stack([np.load(ROOT / E129_RUN / "records" / f"images_{c}_{ti}_{s}.npz")["counts"][:, 2] for s in range(C4.segments)]) for c in range(e.chips_resnet)])
        C = np.full(x.shape[:-1] + (len(COUNTS),), -1)
        C[..., [COUNTS.index(k) for k in ("inferences", "reported", "failed", "declared")]] = x
        out["band_quarter", t] = C, None
    return out


def tables(run_dir, nets):
    rows, V, one = {k: [] for k in ("images", "shares", "declared")}, {}, {}
    for net in nets:
        S = _S[net]
        e, ids = S["e"], S["ids"]
        su, K = np.array([S["part"][b] for b in ids]), np.array([S["use"][b][3] // S["e14"].m for b in ids])
        parts = [p for p in S["checks"] if p in set(su)]
        ck, W = np.array([S["checks"][p] for p in parts], float), e17.resamples(su, e.n_boot, [e.seed_base, 11, S["number"]])
        per_image = np.array([S["per_image"][b] for b in ids], float)                                # inferences per image of a tile
        groups = np.array([S["checks"][p] / per_image[su == p][0] for p in parts])                   # groups of the network per part
        ix = np.array([parts.index(p) for p in su])
        stands = (groups / np.array([K[su == p].sum() for p in parts]))[ix]                          # groups of the network that a watched one stands for, one chip
        data = collect(run_dir, S)
        for (p, t), (C, F) in data.items():
            key, chips = {"network": net, "policy": p, "t_rel": t}, len(C)
            n = C[..., 0].sum(axis=(0, 1, 3)).astype(float)
            each = np.stack([(W * n)[:, su == q].sum(axis=1) for q in parts], axis=1)
            per = {}
            for name in ("reported", "failed", "declared"):
                x = C[..., COUNTS.index(name)]
                st = np.stack([(W * x.sum(axis=(0, 1, 3)))[:, su == q].sum(axis=1) for q in parts], axis=1) / each * ck
                per[name], some = st.sum(axis=1), x.sum(axis=1) > 0
                for q, v, on, k in [("network", per[name], np.ones(len(su), bool), ck.sum())] + [(q, st[:, j], su == q, ck[j]) for j, q in enumerate(parts)]:
                    m = e17.interval(v, e.level)
                    rows["images"].append({**key, "part": q, "groups": int(K[on].sum() * chips), "group_inferences": int(n[on].sum()), "quantity": name, "events": int(x[:, :, on].sum()), "groups_concerned": int(some[:, on].sum()),
                                           **dict(zip(("per_image", "per_image_lo", "per_image_hi"), m)), **dict(zip(("per_group_and_1000", "per_group_and_1000_lo", "per_group_and_1000_hi"), (1000.0 * a / k for a in m)))})
            put = lambda what, v: rows["shares"].append({**key, "quantity": what, **dict(zip(("share", "lo", "hi"), e17.interval(v[np.isfinite(v)], e.level)))})  # noqa: E731,B023
            with np.errstate(invalid="ignore", divide="ignore"):
                V[net, p, t] = per["failed"] / per["reported"]
            put("reports whose first verification fails", V[net, p, t])
            # share of the groups that cause half of the reports: groups in the order of their reports, the most first
            R, own = C[..., 1].sum(axis=1), np.broadcast_to(np.arange(len(ids))[:, None], C.shape[2:4])
            on = np.arange(R.shape[-1])[None] < K[:, None]
            r, o = R[:, on].ravel(), np.tile(own[on], chips)
            s = np.argsort(-r, kind="stable")
            g = W[:, o[s]] * stands[o[s]]
            c = np.cumsum(W[:, o[s]] * (ck / each[0])[ix][o[s]] * r[s], axis=1)                      # reports per image, as above
            if r.any():
                put("groups that cause half of the reports", np.cumsum(g, axis=1)[np.arange(len(g)), (c >= 0.5 * c[:, -1:]).argmax(axis=1)] / g.sum(axis=1))
            if F is not None and p == MAIN:
                f = F.mean(axis=(0, 1)).sum(axis=1)                                                  # per tile, groups that fail
                put("groups that fail on the stored inferences in a read state", (W * stands * f).sum(axis=1) / (W * stands * K).sum(axis=1))
            # groups declared in the images of a chip, per 1000 groups of the network and 1000 images, corrected for the inferences at the end of a part
            x = (C[..., COUNTS.index("declared")].sum(axis=1) > 0).sum(axis=(0, 2))
            whole = per_image * S["images"] * K * chips
            one[net, p, t] = x, stands * whole / n * 1000.0 / S["images"] / chips * 1000.0 / groups.sum(), chips
        for p in POLICIES:
            ages = [t for t in AGES if (p, t) in data or ("band_quarter", t) in data]
            use = [one[net, p if (p, t) in data else "band_quarter", t] for t in ages]                # every report of quarter is one of band_quarter
            sets = [(t, [u]) for t, u in zip(ages, use) if (p, t) in data] + [("mean of the ages", use)]
            for t, u in sets:
                x, w = np.concatenate([a[0] for a in u]), np.concatenate([a[1] for a in u]) / len(u)
                m = rate(x, w, e.level)
                rows["declared"].append({"network": net, "policy": p, "t_rel": t, "ages": len(u), "groups": int(sum(K.sum() * a[2] for a in u)), "groups_declared": int(x.sum()), **dict(zip(("per_1000_groups", "lo", "hi"), m)),
                                         **dict(zip(("groups_per_1000_images", "groups_per_1000_images_lo", "groups_per_1000_images_hi"), (a * groups.sum() / 1000.0 for a in m)))})
            one[net, p] = x, w
    e = _S[nets[0]]["e"]
    claims = [(f"{net}: healthy groups declared faulty per 1000 groups and 1000 images, {MAIN}, mean of the ages, minus {e.declared_bound:g}", tuple(v - e.declared_bound for v in rate(*one[net, MAIN], e.level)), rate_p(*one[net, MAIN], e.declared_bound)) for net in nets]
    for net in nets:
        v = V[net, MAIN, e.t_primary] - e.failed_bound
        claims.append((f"{net}: share of the reports whose first verification fails, {MAIN}, t/t0 = {e.t_primary:g}, minus {e.failed_bound:g}", e17.interval(v[np.isfinite(v)], e.level), e17.p_value(np.round(v[np.isfinite(v)], 9))))
    rows["primary"] = [{"id": f"P{i + 1}", "claim": what, **dict(zip(("estimate", "lo", "hi"), m)), "p_at_most": a, "p_holm": b} for i, ((what, m, a), b) in enumerate(zip(claims, net14.holm([c[2] for c in claims])))]
    for k, v in rows.items():
        net14.write_csv(run_dir / f"{k}.csv", v)
    return rows


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def earlier_vit(t):
    """R0: reports and failed verifications on E18's inferences in use, chip 0, against the records of E18.6."""
    S, bad, n, i6, ip = _S["vit"], 0, 0, AGES.index(t), [list(POLICIES_18).index(p) for p in POLICIES]
    for bi in S["ids"]:
        O, z6 = Watched(bi, 0, t), np.load(ROOT / E186_RUN / "records" / f"tile_{bi}.npz")
        X, _, cd, ck = O.T.use(O.i, t)
        for g, z, E2, ref in O.stream(X, cd, ck):
            _, sums, y, _ = reports(z, E2, ref, S["lim"][O.part], S["tol"][O.part], S["e15"].window, S["e"])
            for p, on in zip(ip, (sums, np.ones(len(y), bool))):
                bad, n = bad + int(z6["reports"][i6, 0, p, g] != on.sum()) + int(z6["failed"][i6, 0, p, g] != (on & y).sum()), n + 2
    return bad, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E12.11")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e = dataclasses.replace(E1211Config(), **({"t_vit": (1e6,), "chips_resnet": 1, "chips_vit": 1, "images": 120, "segments": 1, "dev_chips": 2, "n_boot": 200, "workers": 1} if args.smoke else {}))
    old7, old9, run18, old6 = (ROOT / r for r in (E127_RUN, E129_RUN, E18_RUN, E186_RUN))
    p7 = json.loads((old7 / "config.json").read_text(encoding="utf-8"))["plan"]
    runs = {k: ROOT / "results" / k / p7[n] for k, n in (("E17", "e17_run"), ("E17.2", "e17_2_run"), ("E12.3", "e12_3_run"), ("E12.4", "e12_4_run"), ("E12.6", "e12_6_run"))}
    runs["E17.6"] = ROOT / E176_RUN
    e17c, e15, e14 = plan17(runs["E17"])
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    own = ("E12.11/E12_11_whole_images.py", "E12.11/E12_11_config.py", "E12.11/E12_11_protocol.md", "E12.11/independent/e1211_check.py", "E12.10/E12_10_fixed_width.py", "E12.10/E12_10_config.py", "E12.9/E12_9_more_arrays.py", "E12.9/E12_9_config.py", "E12.8/E12_8_median_time.py",
           "E12.8/E12_8_config.py", "E12.7/E12_7_law_width.py", "E12.7/E12_7_config.py", "E12.6/E12_6_schedule.py", "E12.6/E12_6_config.py", "E12.5/E12_5_intervals.py", "E12.5/E12_5_config.py", "E12.4/E12_4_continuous.py", "E12.4/E12_4_config.py",
           "E12.3/E12_3_confirmation.py", "E12.3/E12_3_config.py", "E12.2/E12_2_policies.py", "E12.2/E12_2_config.py", "E17.2/E17_2_band_width.py", "E17.2/E17_2_config.py", "E17.9/E17_9_more_arrays.py",
           "E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_layer.c", "E18.4/E18_4_renewal_interval.py", "E18.6/E18_6_time_to_find.py", "E18.6/E18_6_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E9/E9_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [r / "config.json" for r in (*runs.values(), old7, old9, run18, old6)] + [runs["E17"] / "limits.csv", runs["E17"] / "partial" / "blocks.json", runs["E12.3"] / "tolerances.csv", runs["E12.4"] / "tolerances.csv", old6 / "tolerances.csv"]
                           + sorted((old9 / "records").glob("images_*.npz")) + [run18 / "partial" / f"{k}_{c}.npz" for k, n in (("use", e.chips_vit), ("dev", e.dev_chips)) for c in range(n)] + sorted((run18 / "records").glob("use_*.npz"))
                           + [e18.DATA / n for n in ("weights_vit_hwa.npz", "test_set.npz")])
    missing = [k for k, v in h0.items() if v is None]
    if missing and not (args.smoke and all("independent" in k for k in missing)):
        print("E12.11: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    dev, use, first = J["blocks"]["dev"], J["blocks"]["use"], {}
    for i, b in enumerate(use):
        first.setdefault(b[0].split(".")[0], i)
    plan = json.loads(json.dumps({"e12_11": dataclasses.asdict(e), "e12_4": dataclasses.asdict(C4), "e18": dataclasses.asdict(C18), "runs": {**{k: v.name for k, v in runs.items()}, "E12.7": old7.name, "E12.9": old9.name, "E18": run18.name, "E18.6": old6.name},
                                  "policies": POLICIES, "counts": COUNTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{e.images} images per chip, {e.chips_resnet} chips of the ResNet-18 at {len(e.t_resnet)} ages, {e.chips_vit} of the transformer at {len(e.t_vit)}")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    view, law = e179.all_chips(runs, run_dir / "chips")
    D17 = e124._D = e127._D = e17.Design(e17c, e14, e15)
    e18._LIB = e18.compiled()
    D = e186._D = e18._D = e18.Design(C18, e14, e15)
    dev18, use18 = D.tiles()
    tol6, T18 = {r["kind"]: r for r in e1210.read_csv(old6 / "tolerances.csv")}, e184.Tables(D, dev18, use18, dataclasses.replace(e, n_boot=1), e14)
    common = {"e": e, "e15": e15, "e14": e14, "images": e.images}
    rows_k = {k: sum(-(-D.M0[n].shape[0] // 128) * -(-D.M0[n].shape[1] // e14.m) * D.hw[n][0] for n in D.M0 if n.startswith("blocks") and e18.kind_of(n) == k) for k in T18.stages}       # group checks per image
    _S["resnet"] = {**common, "net": "resnet", "number": 0, "D": D17, "e17c": e17c, "use": use, "ids": sorted(first.values()) if args.smoke else list(range(len(use))), "chips": e.chips_resnet, "ages": e.t_resnet, "view": view, "law": law,
                    "part": [b[0].split(".")[0] for b in use], "per_image": [int(np.prod(D17.hw[b[0]])) for b in use], "checks": {s: J["checks"][s] for s in dict.fromkeys(b[0].split(".")[0] for b in use)},
                    "lim": e129.quarter_limits(runs["E17"], dev, e17c), "tol": e126.tolerances(runs["E12.3"], runs["E12.4"]), "earlier": () if args.smoke else e129.E129Config().t_images}
    _S["vit"] = {**common, "net": "vit", "number": 1, "D": D, "dev": dev18, "use": use18, "ids": [b for b in range(len(use18)) if not args.smoke or b % 10 == 0], "chips": e.chips_vit, "ages": e.t_vit, "part": [e18.kind_of(b[0]) for b in use18],
                 "per_image": [D.hw[b[0]][0] for b in use18], "checks": rows_k, "lim": {k: tuple(float(r[f"probe_quarter_{q}"]) for q in ("running_sum", "squares", "one")) for k, r in tol6.items()},
                 "tol": {k: {"many": float(r["verification"]), "one": float(r["verification"])} for k, r in tol6.items()}}
    log.info("networks ready (%.0f s)", time.perf_counter() - t0)
    pooled([("dev", (b,), run_dir) for b in range(len(dev18))], e, log, t0, worker)
    V, kd = _S["vit"], np.array([e18.kind_of(b[0]) for b in dev18])
    for s in V["tol"]:
        V["tol"][s]["stored"] = e1210.top(np.concatenate([np.load(run_dir / "records" / f"dev_{b}.npz")["stored"].ravel() for b in np.nonzero(kd == s)[0]]), e.alpha_stored)
    net14.write_csv(run_dir / "tolerances.csv", [{"network": n, "part": s, **dict(zip(("running_sum", "sum_of_squares", "one_inference"), S["lim"][s])), "verification": S["tol"][s]["many"], "verification_one": S["tol"][s]["one"], "stored": S["tol"][s]["stored"],
                                                  "group_checks_per_image": S["checks"][s]} for n, S in _S.items() for s in S["checks"]])
    pooled([("resnet", (c, ti, s), run_dir) for ti in range(len(e.t_resnet)) for c in range(e.chips_resnet) for s in range(e.segments)] + [("vit", (c, ti), run_dir) for ti in range(len(e.t_vit)) for c in range(e.chips_vit)], e, log, t0, worker)

    t1 = time.perf_counter()
    x, y = resnet_job(0, 1e4, 0, C4.images // C4.segments)["counts"][:, 1], np.load(old9 / "records" / "images_0_2_0.npz")["counts"][_S["resnet"]["ids"]][:, 2]
    log.info("R0: ResNet-18, first part of chip 0 at 10^4 t0, band_quarter against E12.9: %d of %d counts differ", int((x[..., [0, 1, 2, 5]] != y).sum()), y.size)
    log.info("R0: transformer, chip 0 at 10^4 t0 on the inferences of E18 against E18.6: %d of %d counts differ (%.0f s)", *earlier_vit(1e4), time.perf_counter() - t1)
    a, b = vit_job(0, 0), np.load(run_dir / "records" / "vit_0_0.npz")
    log.info("R2: chip 0 of the transformer at the first age computed again, every record equal: %s", all(np.array_equal(a[k], b[k]) for k in b))
    log.info("classes right in the transformer: %s", ", ".join(f"t/t0 {t:g} {np.mean([np.load(run_dir / 'records' / f'vit_{c}_{ti}.npz')['right'].sum() for c in range(e.chips_vit)]) / (e.images // e.segments * e.segments):.4f}" for ti, t in enumerate(e.t_vit)))
    for name, rows in tables(run_dir, list(_S)).items():
        for r in rows:
            if name != "images" or r["part"] == "network":
                log.info("%s: %s", name, ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    shutil.rmtree(run_dir / "chips" / "E17")                                   # links only
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
