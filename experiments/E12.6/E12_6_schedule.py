#!/usr/bin/env python3
"""E12.6: does the comparison of E12.5 hold with the best rule for the checksum column, with test reads spread over their
interval, with noise in the conversions, with limits set for noise and age, and at 10^6 t0?

Run from the project root:

    python experiments/E12.6/E12_6_schedule.py              (full run)
    python experiments/E12.6/E12_6_schedule.py --smoke      (pipeline check, on a smoke run of E17)
    python experiments/E12.6/E12_6_schedule.py --resume results/E12.6/<runstamp>

Needs the runs of E17 (files in partial/), E12.3 and E12.4. Outputs per run: results/E12.6/<runstamp>/{config.json, cost.csv,
found.csv, bursts.csv, limits.csv, primary.csv, records/*.npz}, logs/E12.6/E12.6_<runstamp>.log.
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

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
import E12_2_policies as e122  # noqa: E402
from E12_3_config import E123Config  # noqa: E402
import E12_3_confirmation as e123  # noqa: E402
from E12_4_config import REFERENCES, E124Config  # noqa: E402
import E12_4_continuous as e124  # noqa: E402
from E12_5_config import E125Config  # noqa: E402
import E12_5_intervals as e125  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import OFFSETS as ALL_OFFSETS  # noqa: E402
from E17_config import STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E12_6_config import (BURST_FAULTS, BURSTS, E123_RUN, E124_RUN, E125_RUN, E17_RUN, FAULTS, NOISE, POLICIES, RULES,  # noqa: E402
                          E126Config)

EXP = "E12.6"
OFFSET = {"p1_shrunk": "p1", "rows_shrunk": "rows", "dig_p1_shrunk": "dig_p1"}
TESTS = {p: int(p.split("_")[1]) for p in POLICIES if p.startswith(("tests", "spread"))}


class Array(e125.Array):
    """E12.5's array with noise in the conversions. A batch of inputs has the same noise whenever it is read at an age: generator
    (rough, number of inputs, sum of their codes); given is the noise of the next conversion instead."""
    rough, sigma, given = None, 0.0, None

    def outputs(self, X, S):
        y = super().outputs(X, S)
        if not self.sigma:
            return y
        n = self.given
        if n is None:
            n = np.random.default_rng(np.random.SeedSequence([*self.rough, len(X), int(np.rint(255.0 * self.asked.sum()))])).standard_normal(y.shape)
        return y + self.sigma * self.q * n

    def convert(self, X, S, white, z):
        self.asked = X                                                        # the inputs before a fault of a row
        return super().convert(X, S, white, z)


def tolerances(run123, run124):
    """stage -> E12.3's tolerances of the checks on one and on several inferences, E12.4's of the second check on the stored
    inferences and of a probe column."""
    out = {}
    for run, keys in ((run123, ("one", "many")), (run124, ("stored", "move"))):
        with open(run / "tolerances.csv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.setdefault(r["stage"], {}).update({k: float(r[k]) for k in keys})
    return out


def corrupt(c, f):
    """Code of a converter for the reference c with the fault f, which does not pass the array."""
    if f.startswith("adc_"):
        return e141.stuck_code(c, *map(int, f.split("_")[1:]))
    if f.startswith("flip_"):
        u = (c & 255) ^ (1 << int(f[5]))
        return np.where(u > 127, u - 256, u)
    return {"offset_8": np.clip(c + 8, -128, 127), "data_dead": 0 * c}.get(f, c)


def moved(A, S, k, noise):
    """Largest change of a probe code of every group from the renewal, after one common factor, over the mean magnitude of the
    codes, in one read per row of noise (reads x K)."""
    A.given = noise
    cd, _ = A.convert(np.repeat(A.p[None], len(noise), axis=0), S, False, None)
    A.given = None
    y, y0 = cd.astype(float), k["y"]
    dy = np.abs(y - (y @ y0)[:, None] / max(float(y0 @ y0), 1e-12) * y0) / max(float(np.abs(y0).mean()), 1e-12)
    return dy.reshape(len(noise), A.K, A.m).max(axis=2)


def test_reads(A, S, k, noise):
    """n reads of each kind: change of the probe, and whether a reference is off by more than E12.4's steps (n x K each).
    noise: n x 3 x columns."""
    off = []
    for i, r in enumerate(REFERENCES):
        c = np.clip(np.rint(r + A.sigma * noise[:, 1 + i, :A.C]), -128, 127).astype(np.int64)
        if A.fault is not None:
            a = A.fp["g"] * A.m + A.fp["j1"]
            c[:, a] = corrupt(c[:, a], A.fault)
        off.append((np.abs(c - r) > E124Config().reference_steps).reshape(len(c), A.K, A.m).any(axis=2))
    return moved(A, S, k, noise[:, 0]), off


class View:
    """What the policies see of the array in one read state, with its present fault: z of the rules, squared column errors, the
    report of every scheduled test read, and whether the stored test inferences fail E12.4's second check."""

    def __init__(self, A, X, Xt, S, k, reads, noise, tol, move):
        cs, s, cd, ck, _ = A.healthy(X, S, False)
        u = A.statistics(X, cs, s, k, slice(None))
        self.z = {r: u[ALL_OFFSETS.index(OFFSET[r])] / e123.spread_of(k, OFFSET[r]) for r in RULES}
        self.E2 = A.errors(X, cd, ck, k["kappa"]) ** 2
        self.stored = e124.stored(A, Xt, S, k) > tol["stored"]
        self.flag = {}
        for p in reads:
            far, off = test_reads(A, S, k, noise[p])
            if p.startswith("tests"):
                self.flag[p] = (far > tol["move"]) | off[0] | off[1]
            else:
                i = np.arange(len(far))
                self.flag[p] = np.stack([far > move[p], *off])[i % 3, i]


def outcome(v, v0, gg, on, k, A, lim, own, tol, reads, e, w):
    """Per policy the inferences of the reports of group gg, whether the first and the second check fail, and how long the
    first takes; the fault (view v) is there where on is true, else view v0. lim: E17's limits; own: those set anew."""
    cols, out = e122.cols(A, gg), []
    zs, E2 = {r: np.where(on, v.z[r][:, gg], v0.z[r][:, gg]) for r in RULES}, np.where(on[:, None], v.E2[:, cols], v0.E2[:, cols])
    ch, bad1, bad = e124.Checks(E2, k["e"][cols]), (np.sqrt(E2) > tol["one"] * k["e"][cols]).any(axis=1), v.stored[gg]

    def add(a, single=()):
        a, i = np.asarray(a, int), np.asarray(single, int)
        y = np.r_[ch.fail(a, e.n_verify, tol["many"]) if len(a) else np.zeros(0, bool), bad1[i]]
        a, wait = np.r_[a, i], np.r_[np.full(len(a), e.n_verify), np.zeros(len(i), int)]
        ok = y & bad & (a + e.delay + e.n_verify < len(E2) - 1)
        ok[ok] = ch.fail(a[ok] + e.delay, e.n_verify, tol["many"])
        out.append((a, y, wait, ok))

    def sums(r, L):
        a = e122.first_reports(zs[r][:, None], L[:2], w)
        return a[a >= 0], np.nonzero(np.abs(zs[r]) > L[2])[0]
    add(sums("p1_shrunk", lim["p1_shrunk"])[0])
    add(*sums("p1_shrunk", lim["p1_shrunk"]))
    for r in RULES:
        add(*sums(r, own[r]))
    for p, at in reads.items():
        add(at[np.where(on[at], v.flag[p][:, gg], v0.flag[p][:, gg])])
    return out


def dev_job(bi, b, e, e17c, e15, e14, run17):
    """Healthy development arrays under every noise: window statistics of the rules at t0 on E17's read states (noise x rules x
    chips x windows x K x 3), and changes of the probe at every age (noise x ages x chips x states x K)."""
    K = b[3] // e14.m
    cal, far = [], np.zeros((len(NOISE), len(e.t), e17c.dev_chips, e.dev_states, K))
    for si, sigma in enumerate(NOISE):
        for d in range(e17c.dev_chips):
            A = e124.array(b, bi, d, 0, e17c, e15, e14, run17)
            A.__class__ = Array
            A.sigma, store = sigma, e123.codes(run17, "dev", d, bi, "store", 0, e15.n_learn)
            A.rough, A.rng = (e.seed_base, 8, bi, d, 0), np.random.default_rng(np.random.SeedSequence([e17c.seed_base, 2, 0, bi, d, 0]))
            k, X = A.renewed(1.0, *store), e123.codes(run17, "dev", d, bi, "use", 0)
            cs, s, *_ = A.healthy(X, A.read(1.0), False)
            u = A.statistics(X, cs, s, k, slice(None))
            cal.append(np.stack([e17.three(u[ALL_OFFSETS.index(OFFSET[r])] / e123.spread_of(k, OFFSET[r]), e15.window) for r in RULES]))
            for ti, t in enumerate(e.t):
                A.rough, A.rng = (e.seed_base, 8, bi, d, 1 + ti), np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, bi, d, ti]))
                k = A.renewed(max(t / 2.0, 1.0), *store)
                n = np.random.default_rng(np.random.SeedSequence([e.seed_base, 9, bi, d, ti])).standard_normal((e.dev_states, A.C + A.K))
                for q in range(e.dev_states):
                    far[si, ti, d, q] = moved(A, A.read(t), k, n[q:q + 1])[0]
    cal = np.array(cal).reshape((len(NOISE), e17c.dev_chips) + cal[0].shape)
    return {"cal": np.moveaxis(cal, 2, 1).astype(np.float32), "far": far}


def limits_set(run_dir, stage, e, e17c, w):
    """stage -> per noise the limits of every rule, the quantiles of E17, and per noise and age those of the probe for the
    intervals of the spread reads."""
    out = {}
    top = lambda v, a: float(np.quantile(v, 1.0 - a, method="inverted_cdf"))  # noqa: E731
    for s in dict.fromkeys(stage):
        R = [np.load(run_dir / "records" / f"dev_{b}.npz") for b in np.nonzero(stage == s)[0]]
        C = np.concatenate([r["cal"].reshape(len(NOISE), len(RULES), -1, 3) for r in R], axis=2)
        M = np.concatenate([r["far"].reshape(len(NOISE), len(e.t), -1) for r in R], axis=2)
        out[s] = [{"rules": {r: tuple(top(C[i, j, :, q], a) for q, a in enumerate((e17c.alpha_pair, e17c.alpha_pair, e17c.alpha_one))) for j, r in enumerate(RULES)},
                   "move": [{p: top(M[i, ti], e.alpha_window * T / w) for p, T in TESTS.items() if p.startswith("spread")} for ti in range(len(e.t))]}
                  for i in range(len(NOISE))]
    return out


def tile_job(bi, b, e, e17c, e15, e14, run17, tol, lim, new):
    e3, st, w, s5 = E123Config(), b[0].split(".")[0], e15.window, E125Config().seed_base
    if e17c.t == (1.0, 1e4):                                                  # a smoke run
        e3, s5 = dataclasses.replace(e3, seed_base=20261249, t=(1.0, 1e4)), 20261249
    N, K, nS, nT, nP = e15.eval_runs[0] * e15.eval_runs[1], b[3] // e14.m, len(NOISE), len(e.t), len(POLICIES)
    tol, lim = tol[st], {r: lim[r, st] for r in ("p1_shrunk",)}
    rec = {"reports": np.zeros((nS, nT, e.chips, nP, K, 2), np.int32), "caught": np.zeros((nS, nT, e.chips, nP, K), np.int32),
           "declared": np.zeros((nS, nT, e.chips, nP, K), np.int32), "t_caught": np.full((nS, nT, e.fault_chips, len(FAULTS), nP), -1, np.int32),
           "burst": np.zeros((nS, nT, e.fault_chips, len(BURST_FAULTS), len(BURSTS), 8, nP), bool)}
    for c in range(e.chips):
        A = e124.array(b, bi, c, 1, e17c, e15, e14, run17)
        A.__class__ = Array
        g = A.fp["g"]
        r0 = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 4, bi, c]))      # E12.3's onset, E12.5's errors and phase
        r0.integers(0, e3.period_check, K), r0.integers(0, e3.period_probe), [r0.integers(0, x) for x in e3.bit_windows]
        onset = int(r0.integers(0, 1000))
        rs = np.random.default_rng(np.random.SeedSequence([s5, 4, bi, c]))
        starts = np.stack([rs.integers(0, 1000 - L + 1, 8) for L in BURSTS]) + 1000 * np.arange(8)
        reads = {}
        for p, T in TESTS.items():
            step, key = (T, [s5, 5, bi, c, T]) if p.startswith("tests") else (T // 3, [e.seed_base, 5, bi, c, T])
            reads[p] = np.arange(int(np.random.default_rng(np.random.SeedSequence(key)).integers(step)), N, step)
        for si, sigma in enumerate(NOISE):
            for ti, t in enumerate(e.t):
                i17 = e17c.t.index(t)
                A.sigma, A.rough = sigma, (e.seed_base, 6, bi, c, ti)
                noise = {p: np.random.default_rng(np.random.SeedSequence([e.seed_base, 7, bi, c, ti, i])).standard_normal((len(a), 3, A.C + A.K))
                         for i, (p, a) in enumerate(reads.items())}
                A.rng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 3, bi, c, e3.t.index(t) if t in e3.t else len(e3.t)]))
                Xl, Xt = e123.codes(run17, "use", c, bi, "store", i17, e15.n_learn)
                k = A.renewed(max(t / 2.0, 1.0), Xl, Xt)
                X, S = e123.codes(run17, "use", c, bi, "use", i17), A.read(t)
                own = new[st][si]
                see = lambda: View(A, X, Xt, S, k, reads, noise, tol, own["move"][ti])  # noqa: E731,B023
                rest = (k, A, lim, own["rules"], tol, reads, e, w)
                h, always = see(), np.ones(N, bool)
                for gg in range(K):
                    for p, (a, y, wait, d) in enumerate(outcome(h, h, gg, always, *rest)):
                        rec["reports"][si, ti, c, p, gg] = (wait > 0).sum(), (wait == 0).sum()
                        rec["caught"][si, ti, c, p, gg], rec["declared"][si, ti, c, p, gg] = y.sum(), d.sum()
                if c >= e.fault_chips:
                    continue
                for f in dict.fromkeys(FAULTS + BURST_FAULTS):
                    A.fault = f
                    v = see()
                    A.fault = None
                    if f in FAULTS:
                        for p, (a, y, wait, _) in enumerate(outcome(v, h, g, np.arange(N) >= onset, *rest)):
                            x = (a + wait)[(a >= onset) & y]
                            if len(x):
                                rec["t_caught"][si, ti, c, FAULTS.index(f), p] = x.min() - onset
                    if f in BURST_FAULTS:
                        for li, L in enumerate(BURSTS):
                            on = np.zeros(N, bool)
                            for s0 in starts[li]:
                                on[s0:s0 + L] = True
                            for p, (a, y, *_) in enumerate(outcome(v, h, g, on, *rest)):
                                x = a[y]
                                rec["burst"][si, ti, c, BURST_FAULTS.index(f), li, :, p] = [((x >= s0) & (x < s0 + L)).any() for s0 in starts[li]]
    return rec


def worker(arg):
    kind, i, b, e, e17c, e15, e14, run17, run_dir, *rest = arg
    out = Path(run_dir) / "records" / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = (dev_job if kind == "dev" else tile_job)(i, b, e, e17c, e15, e14, Path(run17), *rest)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


def tables(run_dir, e, e15, blocks, tiles, checks):
    su, layer = np.array([b[0].split(".")[0] for b in blocks]), [b[0] for b in blocks]
    stages = [s for s in STAGES if s in set(su)]
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in range(len(blocks))]
    tw, ck = np.array([tiles[n] / layer.count(n) for n in layer]), np.array([checks[s] for s in stages], float)
    N = e15.eval_runs[0] * e15.eval_runs[1]
    by_tiles = lambda v: (W * v * tw).sum(axis=1) / (W * tw).sum(axis=1)  # noqa: E731
    per_check = lambda v: np.stack([(W * v)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1)  # noqa: E731
    rows_c, rows_f, rows_b, V = [], [], [], {}
    for si, ti, pi in np.ndindex(len(NOISE), len(e.t), len(POLICIES)):
        p, key = POLICIES[pi], {"noise": NOISE[si], "policy": POLICIES[pi], "t_rel": e.t[ti]}
        n8, n1, y = (per_check(np.array([v.mean() / N for v in x])) for x in
                     ([r["reports"][si, ti, :, pi, :, 0] for r in R], [r["reports"][si, ti, :, pi, :, 1] for r in R], [r["caught"][si, ti, :, pi] for r in R]))
        rep, got = e17.interval((n8 + n1) @ ck, e.level), e17.interval(y @ ck, e.level)
        d = [r["declared"][si, ti, :, pi] for r in R]
        rows_c.append({**key, "conversions_per_group_and_inference": 48.0 / TESTS[p] if p in TESTS else float(not p.startswith("dig")),
                       "products_per_group_and_inference": (0.0 if p in TESTS else 3.0 if p.startswith("online") else 131.0)
                       + float((n8[0] * e.n_verify + n1[0]) @ ck / ck.sum()) * 17 * 128,
                       "reported_per_image": rep[0], "reported_per_image_lo": rep[1], "reported_per_image_hi": rep[2],
                       "caught_per_image": got[0], "caught_per_image_lo": got[1], "caught_per_image_hi": got[2],
                       "declared_events": int(sum(x.sum() for x in d)), "declared_groups": int(sum((x > 0).sum() for x in d)), "groups": int(sum(x.size for x in d))})
        for fi, f in enumerate(FAULTS):
            x, row = np.stack([r["t_caught"][si, ti, :, fi, pi] for r in R]), {"fault": f, **key}
            for h in e.horizon:
                V["caught", f, p, h, si, ti] = by_tiles(((x >= 0) & (x <= h)).mean(axis=1))
                row[f"caught_{h}"], row[f"caught_{h}_lo"], row[f"caught_{h}_hi"] = e17.interval(V["caught", f, p, h, si, ti], e.level)
            rows_f.append(row)
        for fi, li in np.ndindex(len(BURST_FAULTS), len(BURSTS)):
            f, L = BURST_FAULTS[fi], BURSTS[li]
            V["burst", f, p, L, si, ti] = by_tiles(np.array([r["burst"][si, ti, :, fi, li, :, pi].mean() for r in R]))
            m, lo, hi = e17.interval(V["burst", f, p, L, si, ti], e.level)
            rows_b.append({"fault": f, "inferences": L, **key, "caught": m, "lo": lo, "hi": hi})
    i = e.t.index(e.t_primary)

    def d(kind, f, a, b, h, s):
        what = f"{f} {'caught within' if kind == 'caught' else 'present for'} {h} inferences, {a} minus {b}, noise {NOISE[s]:g}, t/t0 = {e.t_primary:g}"
        return what, V[kind, f, a, h, s, i] - V[kind, f, b, h, s, i]
    claims = [d("caught", "data_line_open", "spread_48", "rows_set", 100, 0), d("caught", "adc_6_1", "spread_48", "rows_set", 100, 0),
              d("caught", "data_line_open", "spread_48", "rows_set", 100, 2), d("caught", "adc_6_1", "spread_48", "rows_set", 100, 2),
              d("burst", "flip_7", "online_set", "spread_48", 10, 0), d("burst", "flip_7", "online_set", "spread_48", 10, 2),
              d("burst", "flip_6", "spread_48", "online_set", 20, 0)]
    p_, prim = [e17.p_value(v) for _, v in claims], []
    for j, ((what, v), a, b) in enumerate(zip(claims, p_, net14.holm(p_))):
        m, lo, hi = e17.interval(v, e.level)
        prim.append({"id": f"P{j + 1}", "claim": what, "estimate": m, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("cost", rows_c), ("found", rows_f), ("bursts", rows_b), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_c, prim


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/")
    ap.add_argument("--out", default="results/E12.6")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17, run123, run124, run125 = E126Config(), (ROOT / args.e17).resolve(), ROOT / E123_RUN, ROOT / E124_RUN, ROOT / E125_RUN
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261249, t=(1.0, 1e4), chips=1, fault_chips=1, n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E12.6/E12_6_schedule.py", "E12.6/E12_6_config.py", "E12.6/E12_6_protocol.md", "E12.6/independent/e126_check.py",
                                        "E12.5/E12_5_intervals.py", "E12.5/E12_5_config.py", "E12.4/E12_4_continuous.py", "E12.4/E12_4_config.py",
                                        "E12.3/E12_3_confirmation.py", "E12.3/E12_3_config.py", "E12.2/E12_2_policies.py", "E12.2/E12_2_config.py",
                                        "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py"))
                           + [run17 / "limits.csv", run123 / "tolerances.csv", run124 / "tolerances.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E12.6: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e12_6": dataclasses.asdict(e), "e17_run": run17.name, "e12_3_run": run123.name, "e12_4_run": run124.name, "e12_5_run": run125.name,
                                  "policies": POLICIES, "noise": NOISE, "references": REFERENCES, "faults": FAULTS, "bursts": BURSTS, "burst_faults": BURST_FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(POLICIES)} policies, {len(NOISE)} levels of noise, {len(e.t)} ages, {len(FAULTS)} faults")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    dev, use, lim, tol = J["blocks"]["dev"], J["blocks"]["use"], e125.limits3(run17), tolerances(run123, run124)
    e124._D, rest = e17.Design(e17c, e14, e15), (e, e17c, e15, e14, str(run17), str(run_dir))
    pooled([("dev", i, b, *rest) for i, b in enumerate(dev)], e, log, t0, worker)
    new = limits_set(run_dir, np.array([b[0].split(".")[0] for b in dev]), e, e17c, e15.window)
    net14.write_csv(run_dir / "limits.csv", [{"stage": s, "noise": n, **{f"{r}_{k_}": x["rules"][r][q] for r in RULES for q, k_ in enumerate(("sum", "squares", "one"))},
                                              **{f"{p}_{t:g}": x["move"][ti][p] for ti, t in enumerate(e.t) for p in x["move"][ti]}} for s, v in new.items() for n, x in zip(NOISE, v)])
    with open(run17 / "limits.csv", newline="", encoding="utf-8") as fh:
        old = {(r["rule"], r["stage"]): [float(r[c]) for c in ("running_sum", "sum_of_squares", "one_inference")] for r in csv.DictReader(fh)
               if (r["arm"], r["limits"]) == (e17.MAIN_ARM, "stage")}
    log.info("R0: limits of the rules set without noise equal E17's: %s", all(np.allclose(new[s][0]["rules"][r], old[r, s], rtol=1e-3) for s in new for r in RULES))
    pooled([("tile", i, b, *rest, tol, lim, new) for i, b in enumerate(use)], e, log, t0, worker)
    if not args.smoke:
        from E12_5_config import POLICIES as OLD
        bad = tot = 0
        for b in range(len(use)):
            x, y = np.load(run_dir / "records" / f"tile_{b}.npz"), np.load(run125 / "records" / f"tile_{b}.npz")
            for p, q in (("online_p1", "online_p1"), ("online_1", "online_1"), ("online_set", "online_1"), ("dig_set", "dig_1"), ("tests_48", "tests_48")):
                for key, ax in (("t_caught", -1), ("burst", -1), ("caught", 2), ("reports", 2)):
                    a, a0 = np.take(x[key][0][:3], POLICIES.index(p), axis=ax), np.take(y[key], OLD.index(q), axis=ax)
                    tot, bad = tot + a.size, bad + int((a != a0).sum())
        log.info("R0: records without noise equal E12.5's for the policies in common: %d values, %d differ", tot, bad)
    rows_c, prim = tables(run_dir, e, e15, use, J["tiles"], J["checks"])
    again, old = tile_job(0, use[0], e, e17c, e15, e14, run17, tol, lim, new), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in rows_c:
        log.info("noise %g, %s, t/t0 %g: %.3f conversions, %.1f products per group and inference, healthy groups per image reported %.1f, caught %.2f, groups declared %d of %d",
                 *list(r.values())[:6], r["caught_per_image"], r["declared_groups"], r["groups"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
