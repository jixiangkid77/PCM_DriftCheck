#!/usr/bin/env python3
"""E12.7: time and verifications until a fault is found, and the verifications without a fault, for the band whose width follows the
variance law, with the limits of E17 and with limits at half the share.

Run from the project root:

    python experiments/E12.7/E12_7_law_width.py              (full run)
    python experiments/E12.7/E12_7_law_width.py --smoke      (pipeline check: four tiles, one chip, 40 images)
    python experiments/E12.7/E12_7_law_width.py --resume results/E12.7/<runstamp>

Needs the runs of E17 (partial/, records/), E17.2 (records/law_*.npz), E12.3, E12.4 and E12.6. Outputs per run:
results/E12.7/<runstamp>/{config.json, cost.csv, found.csv, bursts.csv, images.csv, primary.csv, records/*.npz}, logs/E12.7/E12.7_<runstamp>.log.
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
from pcm_drift.devices import MODELS  # noqa: E402
import E12_2_policies as e122  # noqa: E402
from E12_3_config import E123Config  # noqa: E402
import E12_3_confirmation as e123  # noqa: E402
from E12_4_config import E124Config  # noqa: E402
import E12_4_continuous as e124  # noqa: E402
from E12_5_config import E125Config  # noqa: E402
from E12_6_config import E126Config  # noqa: E402
import E12_6_schedule as e126  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import OFFSETS as ALL_OFFSETS  # noqa: E402
from E17_config import ARMS, MAIN_ARM, STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
from E12_7_config import BURST_FAULTS, BURSTS, CLAIMS, E123_RUN, E124_RUN, E126_RUN, E172_RUN, E17_RUN, FAULTS, POLICIES, WATCHED, E127Config  # noqa: E402

EXP, P1, T_TEST = "E12.7", ALL_OFFSETS.index("p1"), 48
_D = None


def law_factor(run172, bi, c, t):
    """Width of the law over that of t0: E17's chips, arm timed, probe, inputs of the last renewal."""
    return float(np.load(run172 / "records" / f"law_{bi}.npz")["rho17"][[x[0] for x in ARMS].index(MAIN_ARM), 1, 1, E172Config().t.index(t), c])


def limits(run17, run126, blocks, e17c):
    """stage -> limits of E12.6 without noise, limits at half the share from E17's development arrays, and the limit of a probe column per age."""
    out, stage = {}, np.array([b[0].split(".")[0] for b in blocks])
    ai, ui = [x[0] for x in ARMS].index(MAIN_ARM), e17.NAMES.index("p1_shrunk")
    with open(run126 / "limits.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if float(r["noise"]) == 0.0:
                C = np.concatenate([np.load(run17 / "records" / f"cal_{b}.npz")["cal"][ai, ui].reshape(-1, 3) for b in np.nonzero(stage == r["stage"])[0]])
                half = tuple(float(np.quantile(C[:, q], 1.0 - a / 2.0, method="inverted_cdf")) for q, a in enumerate((e17c.alpha_pair, e17c.alpha_pair, e17c.alpha_one)))
                out[r["stage"]] = {"full": tuple(float(r[f"p1_shrunk_{k}"]) for k in ("sum", "squares", "one")), "half": half,
                                   "move": {t: float(r[f"spread_{T_TEST}_{t:g}"]) for t in E126Config().t}}
    return out


def outcome(z, E2, k, cols, lim, tol, flags, at, stored, e, w):
    """Per policy the inferences of the reports, whether the first and both second checks fail, and how long the first takes (E12.6).
    z: statistic over the measured and over the computed width; flags: reports of the test reads at the inferences at."""
    ch, bad1, out = e124.Checks(E2, k["e"][cols]), (np.sqrt(E2) > tol["one"] * k["e"][cols]).any(axis=1), []

    def add(a, single=()):
        a, i = np.asarray(a, int), np.asarray(single, int)
        y = np.r_[ch.fail(a, e.n_verify, tol["many"]) if len(a) else np.zeros(0, bool), bad1[i]]
        a, wait = np.r_[a, i], np.r_[np.full(len(a), e.n_verify), np.zeros(len(i), int)]
        ok = y & stored & (a + e.delay + e.n_verify < len(E2) - 1)
        ok[ok] = ch.fail(a[ok] + e.delay, e.n_verify, tol["many"])
        out.append((a, y, wait, ok))
    for v, L in ((z[0], lim["full"]), (z[1], lim["full"]), (z[1], lim["half"])):
        a = e122.first_reports(v[:len(v) // w * w, None], L[:2], w)
        add(a[a >= 0], np.nonzero(np.abs(v) > L[2])[0])
    if at is not None:
        add(at[flags])
    return out


def tile_job(bi, b, e, e17c, e15, e14, run17, run172, tol, lim):
    """E12.6's arrays without noise: healthy groups, faults that stay and errors that end under the four policies."""
    st, w, N, K, e3 = b[0].split(".")[0], e15.window, e15.eval_runs[0] * e15.eval_runs[1], b[3] // e14.m, E123Config()
    nT, nP, tol, L = len(e.t), len(POLICIES), tol[st], lim[st]
    rec = {"reports": np.zeros((nT, e.chips, nP, K, 2), np.int32), "caught": np.zeros((nT, e.chips, nP, K), np.int32), "declared": np.zeros((nT, e.chips, nP, K), np.int32),
           "t_caught": np.full((nT, e.fault_chips, len(FAULTS), nP), -1, np.int32), "burst": np.zeros((nT, e.fault_chips, len(BURST_FAULTS), len(BURSTS), 8, nP), bool)}
    for c in range(e.chips):
        A = e124.array(b, bi, c, 1, e17c, e15, e14, run17)
        A.__class__ = e126.Array
        g, s0 = A.fp["g"], None
        r0 = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 4, bi, c]))
        r0.integers(0, e3.period_check, K), r0.integers(0, e3.period_probe), [r0.integers(0, x) for x in e3.bit_windows]
        onset = int(r0.integers(0, 1000))
        rs = np.random.default_rng(np.random.SeedSequence([E125Config().seed_base, 4, bi, c]))
        starts = np.stack([rs.integers(0, 1000 - n + 1, 8) for n in BURSTS]) + 1000 * np.arange(8)
        at = np.arange(int(np.random.default_rng(np.random.SeedSequence([E126Config().seed_base, 5, bi, c, T_TEST])).integers(T_TEST // 3)), N, T_TEST // 3)
        i, none = np.arange(len(at)), np.zeros((len(at), 3, A.C + A.K))
        for ti, t in enumerate(e.t):
            i17 = e17c.t.index(t)
            A.rng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 3, bi, c, e3.t.index(t) if t in e3.t else len(e3.t)]))
            Xl, Xt = e123.codes(run17, "use", c, bi, "store", i17, e15.n_learn)
            k = A.renewed(max(t / 2.0, 1.0), Xl, Xt)
            X, S, sp = e123.codes(run17, "use", c, bi, "use", i17), A.read(t), e123.spread_of(k, "p1")
            s0 = sp if s0 is None else s0
            law = s0 * law_factor(run172, bi, c, t)

            def see():
                cs, s, cd, ck, _ = A.healthy(X, S, False)
                u = A.statistics(X, cs, s, k, slice(None))[P1]
                far, off = e126.test_reads(A, S, k, none)
                return (u / sp, u / law), A.errors(X, cd, ck, k["kappa"]) ** 2, np.stack([far > L["move"][t], *off])[i % 3, i], e124.stored(A, Xt, S, k) > tol["stored"]
            h = see()

            def follow(v, gg, on):
                cols = e122.cols(A, gg)
                return outcome([np.where(on, v[0][j][:, gg], h[0][j][:, gg]) for j in (0, 1)], np.where(on[:, None], v[1][:, cols], h[1][:, cols]), k, cols, L, tol,
                               np.where(on[at], v[2][:, gg], h[2][:, gg]), at, v[3][gg], e, w)
            for gg in range(K):
                for p, (a, y, wait, d) in enumerate(follow(h, gg, np.ones(N, bool))):
                    rec["reports"][ti, c, p, gg] = (wait > 0).sum(), (wait == 0).sum()
                    rec["caught"][ti, c, p, gg], rec["declared"][ti, c, p, gg] = y.sum(), d.sum()
            if c >= e.fault_chips:
                continue
            for f in dict.fromkeys(FAULTS + BURST_FAULTS):
                A.fault = f
                v = see()
                A.fault = None
                if f in FAULTS:
                    for p, (a, y, wait, _) in enumerate(follow(v, g, np.arange(N) >= onset)):
                        x = (a + wait)[(a >= onset) & y]
                        if len(x):
                            rec["t_caught"][ti, c, FAULTS.index(f), p] = x.min() - onset
                if f in BURST_FAULTS:
                    for li, n in enumerate(BURSTS):
                        on = np.zeros(N, bool)
                        for a0 in starts[li]:
                            on[a0:a0 + n] = True
                        for p, (a, y, *_) in enumerate(follow(v, g, on)):
                            rec["burst"][ti, c, BURST_FAULTS.index(f), li, :, p] = [((a[y] >= a0) & (a[y] < a0 + n)).any() for a0 in starts[li]]
    return rec


def image_job(c, ti, seg, blocks, ids, e, e4, e17c, e15, e14, run17, run172, tol, lim):
    """E12.4's chip c at one age: every tile watched on every position of one part of its images, without a fault. Per tile, policy and
    group: inferences whose report can be declared, reports, caught by the first check, declared by both second checks."""
    D, t = _D, e.t_images[ti]
    n = e4.images // e4.segments
    a0 = e4.first_image + (c * E124Config().images + seg * E124Config().images // E124Config().segments) % e4.pool
    perm = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 1])).permutation(len(D.T["y"]))
    i17, chip = e17c.t.index(t), e17.Chip(D, MODELS[D.e14.model], (e17c.seed_base, 9, 1, c))
    chip.at(max(t / 2.0, 1.0), 1 + 2 * i17)
    gain = chip.gains("probe")
    chip.at(t, 2 + 2 * i17)
    kept = [blocks[i] for i in ids]
    X, _ = e17.run_images(D, perm[a0:a0 + n], kept, e124.every_position(D, kept, n), chip, gain)
    out = np.zeros((len(ids), len(WATCHED), 8, 4), np.int64)
    for j, bi in enumerate(ids):
        b, st, x = blocks[bi], blocks[bi][0].split(".")[0], X[j]
        X[j] = None
        A, w = e124.array(b, bi, c, 1, e17c, e15, e14, run17), e15.window

        def renewal(i):
            A.rng = np.random.default_rng(np.random.SeedSequence([E124Config().seed_base, 3, bi, c, i]))
            s = E124Config().t[i]
            return A.renewed(max(s / 2.0, 1.0), *e123.codes(run17, "use", c, bi, "store", e17c.t.index(s), e15.n_learn))
        i4 = E124Config().t.index(t)
        s0, k = e123.spread_of(renewal(0), "p1"), renewal(i4)
        A.rng = np.random.default_rng(np.random.SeedSequence([E124Config().seed_base, 4, bi, c, i4, seg]))
        S = A.read(t)
        u, E2 = e124.stream(A, x, S, k, w)
        e124.tests(A, S, k)
        bad = e124.stored(A, e123.codes(run17, "use", c, bi, "store", i17, e15.n_learn)[1], S, k) > tol[st]["stored"]
        ratio = (e123.spread_of(k, "p1") / (s0 * law_factor(run172, bi, c, t))).astype(np.float32)
        N, last = len(u) // w * w, len(u) - e.delay - e.n_verify - 1
        for g in range(A.K):
            cols = e122.cols(A, g)
            r = e122.first_reports(u[:N, g], lim[st]["full"][:2], w)
            y, d = e124.chain(e124.Checks(E2[:, cols], k["e"][cols]), r[r >= 0], e, tol[st], bad[g])
            use = r[r >= 0] <= last
            out[j, 0, g] = max(last + 1, 0), use.sum(), (y & use).sum(), (d[2] & use).sum()
            for p, (a, y, _, d) in enumerate(outcome([u[:, g], u[:, g] * ratio[g]], E2[:, cols], k, cols, lim[st], tol[st], None, None, bad[g], e, w)[1:], 1):
                use = a <= last
                out[j, p, g] = max(last + 1, 0), use.sum(), (y & use).sum(), (d & use).sum()
    return {"counts": out}


def worker(arg):
    kind, name, run_dir = arg[0], arg[1], arg[-1]
    out = run_dir / "records" / f"{kind}_{name}.npz"
    if out.exists():
        return f"{kind}_{name}", 0.0
    t0 = time.perf_counter()
    rec = (tile_job if kind == "tile" else image_job)(*arg[2:-1])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{name}", time.perf_counter() - t0


def tables(run_dir, e, e4, e15, blocks, ids, tiles, checks, windows):
    su, layer = np.array([blocks[b][0].split(".")[0] for b in ids]), [blocks[b][0] for b in ids]
    stages = [s for s in STAGES if s in set(su)]
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in ids]
    tw, ck, N = np.array([tiles[n] / layer.count(n) for n in layer]), np.array([checks[s] for s in stages], float), e15.eval_runs[0] * e15.eval_runs[1]
    by_tiles = lambda v: (W * v * tw).sum(axis=1) / (W * tw).sum(axis=1)  # noqa: E731
    per_check = lambda v: np.stack([(W * v)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1)  # noqa: E731
    three = lambda name, v: dict(zip((name, f"{name}_lo", f"{name}_hi"), e17.interval(v, e.level)))  # noqa: E731
    rows_c, rows_f, rows_b, rows_i, V = [], [], [], [], {}
    for ti, pi in np.ndindex(len(e.t), len(POLICIES)):
        p, key = POLICIES[pi], {"policy": POLICIES[pi], "t_rel": e.t[ti]}
        n, y = (per_check(np.array([v.mean() / N for v in x])) @ ck for x in ([r["reports"][ti, :, pi].sum(axis=-1) for r in R], [r["caught"][ti, :, pi] for r in R]))
        d = [r["declared"][ti, :, pi] for r in R]
        rows_c.append({**key, **three("reports_per_image", n), **three("reports_per_group_and_100", n / ck.sum() * 100.0), **three("caught_per_image", y),
                       "declared_groups": int(sum((x > 0).sum() for x in d)), "groups": int(sum(x.size for x in d))})
        for fi, f in enumerate(FAULTS):
            x, row = np.stack([r["t_caught"][ti, :, fi, pi] for r in R]), {"fault": f, **key}
            for h in e.horizon:
                V["found", f, h, p, ti] = by_tiles(((x >= 0) & (x <= h)).mean(axis=1))
                row.update(three(f"caught_{h}", V["found", f, h, p, ti]))
            rows_f.append(row)
        for fi, li in np.ndindex(len(BURST_FAULTS), len(BURSTS)):
            f, n = BURST_FAULTS[fi], BURSTS[li]
            V["burst", f, n, p, ti] = by_tiles(np.array([r["burst"][ti, :, fi, li, :, pi].mean() for r in R]))
            rows_b.append({"fault": f, "inferences": n, **key, **dict(zip(("caught", "lo", "hi"), e17.interval(V["burst", f, n, p, ti], e.level)))})
    for ti, t in enumerate(e.t_images):
        D = np.stack([np.load(run_dir / "records" / f"images_{c}_{ti}_{s}.npz")["counts"] for c in range(e.chips) for s in range(e4.segments)])
        for pi, p in enumerate(WATCHED):
            C = D[:, :, pi].sum(axis=0)                                       # tiles x groups x counts
            n, row = C[..., 0].sum(axis=1).astype(float), {"policy": p, "t_rel": t, "group_inferences": int(C[..., 0].sum())}
            for j, name in ((1, "reported"), (2, "caught"), (3, "declared")):
                x = C[..., j].sum(axis=1).astype(float)
                rate = np.stack([(W * x)[:, su == s].sum(axis=1) / (W * n)[:, su == s].sum(axis=1) for s in stages], axis=1) @ ck
                per = D[:, :, pi, :, j].reshape(e.chips, e4.segments, len(ids), 8).sum(axis=1)
                row.update({f"{name}_events": int(x.sum()), f"{name}_groups": int((per > 0).sum()), **three(f"{name}_per_image", rate)})
            rows_i.append({**row, "groups": int(sum(blocks[b][3] // 16 for b in ids) * e.chips)})
    i, claims = e.t.index(e.t_primary), []
    for kind, f, n, a, b in CLAIMS:
        claims.append((f"{f} {'caught within' if kind == 'found' else 'present for'} {n} inferences, {a} minus {b}, t/t0 = {e.t_primary:g}", V[kind, f, n, a, i] - V[kind, f, n, b, i]))
    p_, prim = [e17.p_value(v) for _, v in claims], []
    for j, ((what, v), a, b) in enumerate(zip(claims, p_, net14.holm(p_))):
        m, lo, hi = e17.interval(v, e.level)
        prim.append({"id": f"P{j + 1}", "claim": what, "estimate": m, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("cost", rows_c), ("found", rows_f), ("bursts", rows_b), ("images", rows_i), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_c, rows_i, prim


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E12.7")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e4 = E127Config(), E124Config()
    run17, run172, run123, run124, run126 = (ROOT / x for x in (E17_RUN, E172_RUN, E123_RUN, E124_RUN, E126_RUN))
    e17c, e15, e14 = plan17(run17)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    dev, use = J["blocks"]["dev"], J["blocks"]["use"]
    ids = list(range(len(use)))
    if args.smoke:
        first = {}
        for i, b in enumerate(use):
            first.setdefault(b[0].split(".")[0], i)
        ids, e, e4 = sorted(first.values()), dataclasses.replace(e, t=(1.0, 1e4), t_images=(1.0, 1e4), chips=1, fault_chips=1, n_boot=200), dataclasses.replace(e4, images=40, segments=1)
    h0 = net14.file_hashes(base_inputs(("E12.7/E12_7_law_width.py", "E12.7/E12_7_config.py", "E12.7/E12_7_protocol.md", "E12.7/independent/e127_check.py", "E12.6/E12_6_schedule.py", "E12.6/E12_6_config.py",
                                        "E12.5/E12_5_intervals.py", "E12.5/E12_5_config.py", "E12.4/E12_4_continuous.py", "E12.4/E12_4_config.py", "E12.3/E12_3_confirmation.py", "E12.3/E12_3_config.py",
                                        "E12.2/E12_2_policies.py", "E12.2/E12_2_config.py", "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py"))
                           + [run17 / "limits.csv", run123 / "tolerances.csv", run124 / "tolerances.csv", run126 / "limits.csv", run172 / "config.json"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E12.7: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e12_7": dataclasses.asdict(e), "images": e4.images, "segments": e4.segments, "e17_run": run17.name, "e17_2_run": run172.name, "e12_3_run": run123.name, "e12_4_run": run124.name,
                                  "e12_6_run": run126.name, "policies": POLICIES, "watched": WATCHED, "faults": FAULTS, "bursts": BURSTS, "burst_faults": BURST_FAULTS, "claims": CLAIMS, "tiles": ids, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(POLICIES)} policies, {len(e.t)} ages, {len(FAULTS)} faults; {e4.images} images per chip without a fault")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    lim, tol = limits(run17, run126, dev, e17c), e126.tolerances(run123, run124)
    net14.write_csv(run_dir / "limits.csv", [{"stage": s, "limits": k, "sum": v[k][0], "squares": v[k][1], "one": v[k][2]} for s, v in lim.items() for k in ("full", "half")])
    _D = e124._D = e17.Design(e17c, e14, e15)
    log.info("network ready (%.0f s)", time.perf_counter() - t0)
    common = (e17c, e15, e14, run17, run172, tol, lim, run_dir)
    pooled([("tile", i, i, use[i], e, *common) for i in ids], e, log, t0, worker)
    pooled([("images", f"{c}_{ti}_{s}", c, ti, s, use, ids, e, e4, *common) for ti in range(len(e.t_images)) for c in range(e.chips) for s in range(e4.segments)], e, log, t0, worker)
    bad = n = 0
    pi, ti6 = [e126.POLICIES.index("online_set"), e126.POLICIES.index("spread_48")], [E126Config().t.index(t) for t in e.t]
    for b in ids:
        x, y = np.load(run_dir / "records" / f"tile_{b}.npz"), np.load(run126 / "records" / f"tile_{b}.npz")
        for key, ax, chips in (("t_caught", -1, e.fault_chips), ("burst", -1, e.fault_chips), ("caught", 2, e.chips), ("declared", 2, e.chips), ("reports", 2, e.chips)):
            a, a0 = np.take(x[key], [POLICIES.index("measured"), POLICIES.index("tests")], axis=ax), np.take(y[key][0][ti6][:, :chips], pi, axis=ax)
            bad, n = bad + int((a != a0).sum()), n + a.size
    log.info("R0: records of measured and tests equal those of online_set and spread_48 of E12.6 without noise: %d of %d differ", bad, n)
    if not args.smoke:
        bad = n = 0
        for c, ti, s in np.ndindex(e.chips, len(e.t_images), e4.segments):
            x, y = np.load(run_dir / "records" / f"images_{c}_{ti}_{s}.npz")["counts"][:, 0], np.load(run124 / "records" / f"healthy_{c}_{ti}_{s}.npz")["counts"][:, 0][..., [0, 1, 2, 5]]
            bad, n = bad + int((x != y).sum()), n + x.size
        log.info("R0: counts of online_p1 on whole images equal E12.4's: %d of %d differ", bad, n)
    again, old = tile_job(ids[0], use[ids[0]], e, *common[:-1]), np.load(run_dir / "records" / f"tile_{ids[0]}.npz")
    log.info("R2: first tile computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    rows_c, rows_i, prim = tables(run_dir, e, e4, e15, use, ids, J["tiles"], J["checks"], e15.window)
    for r in rows_c:
        log.info("%s, t/t0 %g: healthy groups reported per image %.1f, per group and 100 inferences %.4f, caught per image %.2f, declared %d of %d", r["policy"], r["t_rel"], r["reports_per_image"],
                 r["reports_per_group_and_100"], r["caught_per_image"], r["declared_groups"], r["groups"])
    for r in rows_i:
        log.info("whole images, %s, t/t0 %g: reported per image %.1f, caught %.2f, declared %d events in %d of %d groups", r["policy"], r["t_rel"], r["reported_per_image"], r["caught_per_image"], r["declared_events"], r["declared_groups"], r["groups"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
