#!/usr/bin/env python3
"""E12.4: the rule of E17 on every position of thousands of images without a fault: groups reported, caught and declared
faulty, with a second check on 8 inferences in use or on the stored test inferences; and test reads every 100 inferences
against the rule.

Run from the project root:

    python experiments/E12.4/E12_4_continuous.py              (full run)
    python experiments/E12.4/E12_4_continuous.py --smoke      (pipeline check, on the tiles of a smoke run of E17)
    python experiments/E12.4/E12_4_continuous.py --resume results/E12.4/<runstamp>

Needs the run of E17 with its files in partial/ and the run of E12.3. Outputs per run: results/E12.4/<runstamp>/{config.json,
tolerances.csv, healthy.csv, found.csv, bursts.csv, by_stage.csv, primary.csv, records/*.npz}, logs/E12.4/E12.4_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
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
from E12_3_config import POLICIES as POLICIES123, E123Config  # noqa: E402
import E12_3_confirmation as e123  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E14_4_costly_faults import base_inputs, limits17, plan17, pooled, start  # noqa: E402
from E15_config import OFFSETS as ALL_OFFSETS  # noqa: E402
from E17_config import STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E12_4_config import BURST_FAULTS, BURSTS, E123_RUN, E17_RUN, FAULTS, POLICIES, REFERENCES, SECOND, E124Config  # noqa: E402

EXP = "E12.4"
P1 = ALL_OFFSETS.index("p1")
CHUNK = 32000                                                                 # inferences computed at a time
_D = None


# ---------------------------------------------------------------------------
# what the policies see
# ---------------------------------------------------------------------------

def stream(A, X, S, k, w):
    """Reports of the rule need u (inferences x K, over the spread); checks need the squared column errors."""
    sp, U, E = e123.spread_of(k, "p1"), [], []
    for i in range(0, len(X), CHUNK):
        x = X[i:i + CHUNK] / 255.0
        cs, s, cd, ck, _ = A.healthy(x, S, False)
        U.append((A.statistics(x, cs, s, k, slice(None))[P1] / sp).astype(np.float32))
        E.append((A.errors(x, cd, ck, k["kappa"]) ** 2).astype(np.float32))
    return np.concatenate(U), np.concatenate(E)


def tests(A, S, k):
    """Per group: the largest change of a data column's probe code from the renewal, after one common factor, over the mean
    magnitude of the codes; and the largest error of the references, in steps."""
    y, _ = A.convert(A.p[None], S, False, None)
    y = y[0].astype(float)
    dy = y - float(y @ k["y"]) / max(float(k["y"] @ k["y"]), 1e-12) * k["y"]
    ref, f = np.zeros(A.K), A.fault
    if f is not None:                                                         # the references do not pass the array
        r = np.array(REFERENCES)
        c = e141.stuck_code(r, *map(int, f.split("_")[1:])) if f.startswith("adc_") else r + 8 if f == "offset_8" else 0 * r if f == "data_dead" else r
        ref[A.fp["g"]] = np.abs(c - r).max()
    return (np.abs(dy) / max(float(np.abs(k["y"]).mean()), 1e-12)).reshape(A.K, A.m).max(axis=1), ref


def stored(A, Xt, S, k):
    """Per group the largest rms error of a column in the stored test inferences over its value at the renewal."""
    cd, ck = A.convert(Xt, S, False, None)
    return A.by_group((np.sqrt((A.errors(Xt, cd, ck, k["kappa"]) ** 2).mean(axis=0)) / k["e"])[None])[0]


class Checks:
    """Root mean square errors of the 17 columns of a group over n inferences after any start."""

    def __init__(self, E2, e_ref):
        self.c, self.e = np.concatenate([np.zeros((1, E2.shape[1])), np.cumsum(E2, axis=0, dtype=np.float64)]), e_ref

    def fail(self, at, n, tol):
        a = np.minimum(np.asarray(at, int) + 1, len(self.c) - 1 - n)
        return (np.sqrt(np.maximum(self.c[a + n] - self.c[a], 0.0) / n) > tol * self.e).any(axis=1)


def chain(ch, at, e, tol, bad):
    """First check of every report, and the second checks where the short one ends before the stream does. bad: whether
    the group fails on the stored inferences in the present read state."""
    at = np.asarray(at, int)
    y = ch.fail(at, e.n_verify, tol["many"]) if len(at) else np.zeros(0, bool)
    ok = y & (at + e.delay + e.n_verify < len(ch.c) - 1)
    d = np.zeros((len(SECOND), len(at)), bool)
    d[0, ok] = ch.fail(at[ok] + e.delay, e.n_verify, tol["many"])
    d[1] = ok & bad
    d[2] = d[0] & d[1]
    return y, d


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def array(b, bi, c, si, e17c, e15, e14, run17):
    A = e123.make(_D, b, bi, c, si, e15, e14, run17, e17c.seed_base)
    return A


def dev_job(bi, b, e, e17c, e15, e14, run17):
    """Healthy development arrays at every age: errors in the stored inferences and column changes of the probe."""
    kept, move = [], []
    for c in range(e17c.dev_chips):
        A = array(b, bi, c, 0, e17c, e15, e14, run17)
        A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, 0, bi, c]))
        Xl, Xt = e123.codes(run17, "dev", c, bi, "store", 0, e15.n_learn)
        for t in e.t:
            k = A.renewed(max(t / 2.0, 1.0), Xl, Xt)
            for _ in range(e.dev_states):
                S = A.read(t)
                kept.append(stored(A, Xt, S, k))
                move.append(tests(A, S, k)[0])
    return {"stored": np.array(kept, np.float32), "move": np.array(move)}


def tolerances(run_dir, run123, stage, e):
    """Per stage: E12.3's tolerance of a check on 8 inferences, that of one on the stored inferences, limit of a column's
    change."""
    with open(run123 / "tolerances.csv", newline="", encoding="utf-8") as fh:
        many = {r["stage"]: float(r["many"]) for r in csv.DictReader(fh)}
    out = {}
    for s in dict.fromkeys(stage):
        R = [np.load(run_dir / "records" / f"dev_{b}.npz") for b in np.nonzero(stage == s)[0]]
        q = lambda key, a: float(np.quantile(np.concatenate([r[key].ravel() for r in R]), 1.0 - a, method="inverted_cdf"))  # noqa: E731
        out[s] = {"many": many[s], "stored": q("stored", e.alpha_stored), "move": q("move", e.alpha_probe)}
    return out


def every_position(D, blocks, n):
    """All output positions of n images in the order in which they are computed, per tile."""
    out = []
    for b in blocks:
        h, w = D.hw[b[0]]
        i = np.arange(n * h * w, dtype=np.int64)
        out.append(np.stack([i // (h * w), i // w % h, i % w], axis=1).astype(np.int32))
    return out


def healthy_job(c, ti, seg, blocks, e, e17c, e15, e14, run17, tol, lim):
    """Chip c at age t: images of one segment run through the network, every tile watched on every position."""
    D, t = _D, e.t[ti]
    n = e.images // e.segments
    a = e.first_image + (c * e.images + seg * n) % e.pool
    perm = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 1])).permutation(len(D.T["y"]))
    i17 = e17c.t.index(t)
    chip = e17.Chip(D, MODELS[D.e14.model], (e17c.seed_base, 9, 1, c))
    chip.at(max(t / 2.0, 1.0), 1 + 2 * i17)
    gain = chip.gains("probe")
    chip.at(t, 2 + 2 * i17)
    X, _ = e17.run_images(D, perm[a:a + n], blocks, every_position(D, blocks, n), chip, gain)
    keep = {f"x{i}": X[i].copy() for i in (0, len(blocks) - 1)} if (c, ti, seg) == (0, len(e.t) - 1, 0) else {}      # for the independent check
    # tiles x policies x groups x (inferences whose report can be declared, reports, caught, declared short, stored, twice)
    out = np.zeros((len(blocks), 2, 8, 6), np.int64)
    for bi, b in enumerate(blocks):
        st, x = b[0].split(".")[0], X[bi]
        X[bi] = None
        A = array(b, bi, c, 1, e17c, e15, e14, run17)
        A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 3, bi, c, ti]))
        Xl, Xt = e123.codes(run17, "use", c, bi, "store", i17, e15.n_learn)
        k = A.renewed(max(t / 2.0, 1.0), Xl, Xt)
        A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 4, bi, c, ti, seg]))
        S = A.read(t)
        u, E2 = stream(A, x, S, k, e15.window)
        N = len(u) // e15.window * e15.window
        (move, _), bad = tests(A, S, k), stored(A, Xt, S, k) > tol[st]["stored"]
        last = len(u) - e.delay - e.n_verify - 1                              # reports up to here can pass every check
        L = lim["p1_shrunk", st]
        for g in range(A.K):
            ch = Checks(E2[:, e122.cols(A, g)], k["e"][e122.cols(A, g)])
            r = e122.first_reports(u[:N, g], L, e15.window)
            flagged = move[g] > tol[st]["move"]
            phase = int(np.random.default_rng(np.random.SeedSequence([e.seed_base, 5, bi, c])).integers(e.period_tests))
            for p, at in enumerate((r[r >= 0], np.arange(phase, len(u), e.period_tests) if flagged else np.zeros(0, int))):
                y, d = chain(ch, at, e, tol[st], bad[g])
                use = at <= last
                out[bi, p, g] = (max(last + 1, 0), use.sum(), (y & use).sum(), *((x & use).sum() for x in d))
    return {"counts": out, **keep}


def fault_job(bi, b, e, e17c, e15, e14, run17, tol, lim):
    """E12.3's faults on E17's inputs, with E12.3's arrays, read states, onsets and bursts."""
    e3, st, w, nv = E123Config(), b[0].split(".")[0], e15.window, e.n_verify
    if e17c.t == (1.0, 1e4):                                                  # a smoke run
        e3 = dataclasses.replace(e3, seed_base=20261249, t=(1.0, 1e4))
    N, nT, nP = e15.eval_runs[0] * e15.eval_runs[1], len(e.t), len(POLICIES)
    rec = {"t_caught": np.full((nT, e.fault_chips, len(FAULTS), nP), -1, np.int32),
           "t_declared": np.full((nT, e.fault_chips, len(FAULTS), nP, len(SECOND)), -1, np.int32),
           "burst": np.zeros((nT, e.fault_chips, len(BURST_FAULTS), len(BURSTS), 8, nP), bool), "move": np.zeros((nT, e.fault_chips, 1 + len(FAULTS)), bool)}
    for c in range(e.fault_chips):
        A = array(b, bi, c, 1, e17c, e15, e14, run17)
        g = A.fp["g"]
        r0 = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 4, bi, c]))      # E12.3's draws, in its order
        r0.integers(0, e3.period_check, A.K), r0.integers(0, e3.period_probe), [r0.integers(0, x) for x in e3.bit_windows]
        onset = int(r0.integers(0, 1000))
        starts = np.stack([r0.integers(0, 1000 - L + 1, 8) for L in BURSTS]) + 1000 * np.arange(8)
        phase = int(np.random.default_rng(np.random.SeedSequence([e.seed_base, 5, bi, c])).integers(e.period_tests))
        reads, cols = np.arange(phase, N, e.period_tests), e122.cols(A, g)
        for ti, t in enumerate(e.t):
            i17 = e17c.t.index(t)
            A.rng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 3, bi, c, e3.t.index(t)]))
            Xl, Xt = e123.codes(run17, "use", c, bi, "store", i17, e15.n_learn)
            k = A.renewed(max(t / 2.0, 1.0), Xl, Xt)
            X, S = np.load(run17 / "partial" / f"use_{c}.npz")[f"use_{i17}_{bi}"], A.read(t)

            def seen():
                u, E2 = stream(A, X, S, k, w)
                move, ref = tests(A, S, k)
                return u[:, g], E2[:, cols], bool(move[g] > tol[st]["move"] or ref[g] > e.reference_steps), bool(stored(A, Xt, S, k)[g] > tol[st]["stored"])

            def outcome(on, u, E2, flag, bad):
                """Per policy reports, first and second checks; on: whether the fault is there at each inference."""
                ch = Checks(E2, k["e"][cols])
                r = e122.first_reports(u[:, None], lim["p1_shrunk", st], w)
                at = [r[r >= 0], reads[np.where(on[reads], flag, u0[2])]]
                at.append(np.sort(np.concatenate(at)))
                return [(a, *chain(ch, a, e, tol[st], bad)) for a in at]
            u0 = seen()
            rec["move"][ti, c, 0] = u0[2]
            for fi, f in enumerate(FAULTS):
                A.fault = f
                u1 = seen()
                A.fault = None
                rec["move"][ti, c, 1 + fi] = u1[2]
                mixed = lambda on: (np.where(on, u1[0], u0[0]), np.where(on[:, None], u1[1], u0[1]))  # noqa: E731,B023
                on = np.arange(N) >= onset
                for p, (a, y, d) in enumerate(outcome(on, *mixed(on), *u1[2:])):
                    ok = a >= onset
                    if (ok & y).any():
                        rec["t_caught"][ti, c, fi, p] = a[ok & y][0] + nv - onset
                    for j in range(len(SECOND)):
                        if (ok & d[j]).any():
                            rec["t_declared"][ti, c, fi, p, j] = a[ok & d[j]][0] + e.delay + nv - onset
                if f in BURST_FAULTS:
                    for li, L in enumerate(BURSTS):
                        on = np.zeros(N, bool)
                        for s0 in starts[li]:
                            on[s0:s0 + L] = True
                        for p, (a, y, _) in enumerate(outcome(on, *mixed(on), *u1[2:])):
                            hit = a[y]
                            for si, s0 in enumerate(starts[li]):
                                rec["burst"][ti, c, BURST_FAULTS.index(f), li, si, p] = ((hit >= s0) & (hit < s0 + L)).any()
    return rec


def worker(arg):
    kind, tag, what, e, e17c, e15, e14, run17, run_dir, tol, lim = arg
    out = Path(run_dir) / "records" / f"{kind}_{tag}.npz"
    if out.exists():
        return f"{kind}_{tag}", 0.0
    t0, run17 = time.perf_counter(), Path(run17)
    if kind == "dev":
        rec = dev_job(tag, what, e, e17c, e15, e14, run17)
    elif kind == "fault":
        rec = fault_job(tag, what, e, e17c, e15, e14, run17, tol, lim)
    else:
        rec = healthy_job(*map(int, tag.split("_")), what, e, e17c, e15, e14, run17, tol, lim)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{tag}", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def upper(x, w, level):
    """Upper bound of the sum of w times a Poisson mean from the counts x (gamma approximation of Fay and Feuer)."""
    y, v, m = float((w * x).sum()), float((w * w * x).sum()), float(w.max())
    return (v + m * m) / (2.0 * (y + m)) * chi2.ppf(level, 2.0 * (y + m) ** 2 / (v + m * m))


def tables(run_dir, run123, e, blocks, tiles, checks):
    su, layer = np.array([b[0].split(".")[0] for b in blocks]), [b[0] for b in blocks]
    stages = [s for s in STAGES if s in set(su)]
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    ck, tw = np.array([checks[s] for s in stages], float), np.array([tiles[n] / layer.count(n) for n in layer])
    K = np.array([b[3] // 16 for b in blocks])
    per_day = e.images_per_second * 86400.0
    rows_h, rows_f, rows_b, rows_s, V = [], [], [], [], {}
    for ti, t in enumerate(e.t):
        C = sum(np.load(run_dir / "records" / f"healthy_{c}_{ti}_{s}.npz")["counts"] for c in range(e.chips) for s in range(e.segments))
        D = np.stack([np.load(run_dir / "records" / f"healthy_{c}_{ti}_{s}.npz")["counts"] for c in range(e.chips) for s in range(e.segments)])
        for p in (0, 1):
            n = C[:, p, :, 0].sum(axis=1).astype(float)                       # group inferences of a tile
            row = {"policy": POLICIES[p], "t_rel": t, "group_inferences": int(n.sum())}
            for j, name in ((1, "reported"), (2, "caught"), (3, "declared_short"), (4, "declared_stored"), (5, "declared_twice")):
                x = C[:, p, :, j].sum(axis=1).astype(float)
                sw = np.array([[(W[:, su == s] @ v[su == s]) for s in stages] for v in (x, n)])     # 2 x stages x replicates
                rate = (sw[0] / sw[1] * ck[:, None]).sum(axis=0)
                est, lo, hi = e17.interval(rate, e.level)
                w = np.array([ck[stages.index(s)] / n[su == s].sum() for s in su])
                hi95 = upper(x, w, 0.95)
                row.update({f"{name}_events": int(x.sum()), f"{name}_groups": int(sum((D[:, i, p, :K[i], j].reshape(e.chips, e.segments, -1).sum(axis=1) > 0).sum()
                                                                                     for i in range(len(blocks)))),
                            f"{name}_per_image": est, f"{name}_per_image_lo": lo, f"{name}_per_image_hi": hi, f"{name}_per_image_upper95": hi95,
                            f"{name}_per_day": est * per_day})
            row["array_groups"] = int(K.sum() * e.chips)
            rows_h.append(row)
    R = [dict(np.load(run_dir / "records" / f"fault_{b}.npz")) for b in range(len(blocks))]
    R3 = [np.load(run123 / "records" / f"tile_{b}.npz") for b in range(len(blocks))] if run123 else None
    by_tiles = lambda v: (W * v * tw).sum(axis=1) / (W * tw).sum(axis=1)  # noqa: E731
    within = lambda t_, h: ((t_ >= 0) & (t_ <= h)).mean(axis=1)  # noqa: E731
    per_image = np.array([np.prod(_D.hw[n]) for n in layer])
    for ti, t in enumerate(e.t):
        for fi, f in enumerate(FAULTS):
            for pi, p in enumerate(POLICIES):
                tc, td = np.stack([r["t_caught"][ti, :, fi, pi] for r in R]), np.stack([r["t_declared"][ti, :, fi, pi] for r in R])
                row = {"fault": f, "policy": p, "t_rel": t}
                for h in e.horizon:
                    V["caught", f, p, h, ti] = by_tiles(within(tc, h))
                    row[f"caught_{h}"], row[f"caught_{h}_lo"], row[f"caught_{h}_hi"] = e17.interval(V["caught", f, p, h, ti], e.level)
                for j, s in enumerate(SECOND):
                    V["declared", f, p, s, ti] = by_tiles(within(td[..., j], e.horizon[-1] + e.delay))
                    row[f"declared_{s}"], row[f"declared_{s}_lo"], row[f"declared_{s}_hi"] = e17.interval(V["declared", f, p, s, ti], e.level)
                rows_f.append(row)
            src = [(p, np.stack([r["t_caught"][ti, :, fi, pi] for r in R])) for pi, p in enumerate(POLICIES)]
            if R3:                                                            # the policies of E12.3 on the same faults
                src += [(p, np.stack([r["t_caught"][ti, :, fi, pi] for r in R3])) for pi, p in enumerate(POLICIES123) if p != "online_p1"]
            for p, tc in src:
                for s in stages:
                    v = {n: float(within(tc, n * per_image[:, None])[su == s].mean()) for n in (1, 10)}
                    rows_s.append({"fault": f, "policy": p, "t_rel": t, "stage": s, "caught_within_1_image": v[1], "caught_within_10_images": v[10]})
        for fi, f in enumerate(BURST_FAULTS):
            for li, L in enumerate(BURSTS):
                for pi, p in enumerate(POLICIES):
                    V["burst", f, p, L, ti] = by_tiles(np.array([r["burst"][ti, :, fi, li, :, pi].mean() for r in R]))
                    est, lo, hi = e17.interval(V["burst", f, p, L, ti], e.level)
                    rows_b.append({"fault": f, "inferences": L, "policy": p, "t_rel": t, "caught": est, "lo": lo, "hi": hi})
    i, at = e.t.index(e.t_primary), f"t/t0 = {e.t_primary:g}"
    c = lambda f, p, h: V["caught", f, p, h, i]  # noqa: E731
    b5 = lambda f, p, h: V["burst", f, p, h, i]  # noqa: E731
    claims = [("P1", f"data_line_open caught within 100 inferences, tests_100 minus online_p1, {at}", c("data_line_open", "tests_100", 100) - c("data_line_open", "online_p1", 100)),
              ("P2", f"adc_6_1 caught within 100 inferences, tests_100 minus online_p1, {at}", c("adc_6_1", "tests_100", 100) - c("adc_6_1", "online_p1", 100)),
              ("P3", f"adc_6_1 present for 50 inferences, online_p1 minus tests_100, {at}", b5("adc_6_1", "online_p1", 50) - b5("adc_6_1", "tests_100", 50)),
              ("P4", f"adc_6_1 present for 100 inferences, online_p1 minus tests_100, {at}", b5("adc_6_1", "online_p1", 100) - b5("adc_6_1", "tests_100", 100)),
              ("P5", f"data_dead declared by online_p1, second check stored minus short, {at}", V["declared", "data_dead", "online_p1", "stored", i] - V["declared", "data_dead", "online_p1", "short", i])]
    p_, prim = [e17.p_value(v) for _, _, v in claims], []
    for (pid, what, v), a, b in zip(claims, p_, net14.holm(p_)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("healthy", rows_h), ("found", rows_f), ("bursts", rows_b), ("by_stage", rows_s), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_h, prim


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/")
    ap.add_argument("--out", default="results/E12.4")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17, run123 = E124Config(), (ROOT / args.e17).resolve(), ROOT / E123_RUN
    e17c, e15, e14 = plan17(run17)
    if args.smoke:                                                            # images of E14's evaluation, tiles of development
        e = dataclasses.replace(e, seed_base=20261249, t=(1.0, 1e4), chips=1, fault_chips=1, first_image=1000, pool=200, images=200, segments=2, horizon=(100, 1000), n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E12.4/E12_4_continuous.py", "E12.4/E12_4_config.py", "E12.4/E12_4_protocol.md", "E12.4/independent/e124_check.py",
                                        "E12.3/E12_3_confirmation.py", "E12.3/E12_3_config.py", "E12.2/E12_2_policies.py", "E12.2/E12_2_config.py",
                                        "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py")) + [run17 / "limits.csv", run123 / "tolerances.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E12.4: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e12_4": dataclasses.asdict(e), "e17_run": run17.name, "e12_3_run": run123.name, "policies": POLICIES, "second": SECOND, "faults": FAULTS,
                                  "bursts": BURSTS, "burst_faults": BURST_FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{e.chips} chips x {e.images} images, {len(e.t)} ages, {len(FAULTS)} faults")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    dev, use, lim = J["blocks"]["dev"], J["blocks"]["use"], limits17(run17, ("p1_shrunk",), "stage")
    _D = e17.Design(e17c, e14, e15)
    rest = (e, e17c, e15, e14, str(run17), str(run_dir))
    pooled([("dev", i, b, *rest, None, None) for i, b in enumerate(dev)], e, log, t0, worker)
    tol = tolerances(run_dir, run123, np.array([b[0].split(".")[0] for b in dev]), e)
    net14.write_csv(run_dir / "tolerances.csv", [{"stage": s, **v} for s, v in tol.items()])
    pooled([("fault", i, b, *rest, tol, lim) for i, b in enumerate(use)], e, log, t0, worker)
    if not args.smoke:
        bad = tot = 0
        for b in range(len(use)):
            x, y = np.load(run_dir / "records" / f"fault_{b}.npz")["t_caught"][..., 0], np.load(run123 / "records" / f"tile_{b}.npz")["t_caught"][..., POLICIES123.index("online_p1")]
            tot, bad = tot + x.size, bad + int((x != y).sum())
        log.info("R0: inference at which online_p1 catches a fault equals E12.3's: %d cases, %d differ", tot, bad)
    pooled([("healthy", f"{c}_{ti}_{s}", use, *rest, tol, lim) for ti in range(len(e.t)) for s in range(e.segments) for c in range(e.chips)], e, log, t0, worker)
    rows_h, prim = tables(run_dir, None if args.smoke else run123, e, use, J["tiles"], J["checks"])
    again, old = fault_job(0, use[0], e, e17c, e15, e14, run17, tol, lim), np.load(run_dir / "records" / "fault_0.npz")
    log.info("R2: the faults of tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in rows_h:
        log.info("%s, t/t0 %g: healthy groups per image reported %.2f, caught %.3f; declared after the second check %s", r["policy"], r["t_rel"], r["reported_per_image"],
                 r["caught_per_image"], ", ".join(f"{s} {r[f'declared_{s}_per_image']:.4f} ({r[f'declared_{s}_events']} events, at most {r[f'declared_{s}_per_image_upper95']:.4f})" for s in SECOND))
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
