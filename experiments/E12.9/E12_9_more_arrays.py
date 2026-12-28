#!/usr/bin/env python3
"""E12.9: time and verifications until a fault is found, errors that end, and reports without a fault, on 976 arrays, and whole images on 549.

Run from the project root:

    python experiments/E12.9/E12_9_more_arrays.py              (full run)
    python experiments/E12.9/E12_9_more_arrays.py --smoke      (pipeline check: four tiles, chips 0 to 8, two ages, 120 whole images)
    python experiments/E12.9/E12_9_more_arrays.py --resume results/E12.9/<runstamp>

Needs the runs of E17, E17.2 and E17.6 with partial/ and records/, and those of E12.3, E12.4, E12.6, E12.7 and E12.8. Outputs per run:
results/E12.9/<runstamp>/{config.json, limits.csv, found.csv, cost.csv, bursts.csv, images.csv, primary.csv, records/*.npz}, logs/E12.9/E12.9_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"         # one code path of the matrix library on every processor, the one of the stored input codes

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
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
from E12_4_config import E124Config  # noqa: E402
import E12_4_continuous as e124  # noqa: E402
from E12_5_config import E125Config  # noqa: E402
from E12_6_config import E126Config  # noqa: E402
import E12_6_schedule as e126  # noqa: E402
from E12_7_config import BURSTS as BURSTS_7, FAULTS, E127Config  # noqa: E402
import E12_7_law_width as e127  # noqa: E402
from E12_8_config import COSTLY  # noqa: E402
import E12_8_median_time as e128  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import OFFSETS as ALL_OFFSETS  # noqa: E402
from E17_config import ARMS, MAIN_ARM  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_9_more_arrays as e179  # noqa: E402
from E12_9_config import BURST_FAULTS, BURSTS, E127_RUN, E128_RUN, E176_RUN, POLICIES, E129Config  # noqa: E402

EXP, P1, NONE, T_TEST = "E12.9", ALL_OFFSETS.index("p1"), ALL_OFFSETS.index("none"), e127.T_TEST


def quarter_limits(run17, blocks, e17c):
    """stage -> limits of the two window sums and of one inference at a quarter of E17's shares."""
    stage, out = np.array([b[0].split(".")[0] for b in blocks]), {}
    ai, ui = [x[0] for x in ARMS].index(MAIN_ARM), e17.NAMES.index("p1_shrunk")
    for s in dict.fromkeys(stage):
        C = np.concatenate([np.load(run17 / "records" / f"cal_{b}.npz")["cal"][ai, ui].reshape(-1, 3) for b in np.nonzero(stage == s)[0]])
        out[s] = tuple(float(np.quantile(C[:, q], 1.0 - a / 4.0, method="inverted_cdf")) for q, a in enumerate((e17c.alpha_pair, e17c.alpha_pair, e17c.alpha_one)))
    return out


def outcomes(z, E2, k, cols, lim, equal, tol, flags, at, e7, w):
    """Per policy the inferences of the reports, whether the first check fails and how long it takes, in the order of time. z: statistic with the
    centre at zero over the width of t0, and with the probe over the width of the law and of the median."""
    ch, bad1, out = e124.Checks(E2, k["e"][cols]), (np.sqrt(E2) > tol["one"] * k["e"][cols]).any(axis=1), []
    by = lambda L, f: (L[0] * f, L[1] * f * f)  # noqa: E731
    for v, L in ((z[0], lim["zero"]), (z[1], lim["full"][:2]), (z[0], by(lim["zero"], equal["constant"])), (z[1], by(lim["full"], equal["sums"])), (z[1], lim["full"]), (z[1], lim["half"]), (None, None),
                 (z[1], lim["quarter"][:2]), (z[2], lim["quarter"][:2]), (z[1], lim["quarter"])):
        one = np.zeros(0, int)
        if v is None:
            a = at[flags]
        else:
            a = e122.first_reports(v[:len(v) // w * w, None], L[:2], w)
            a = a[a >= 0]
            one = np.nonzero(np.abs(v) > L[2])[0] if len(L) > 2 else one
        y = np.r_[ch.fail(a, e7.n_verify, tol["many"]) if len(a) else np.zeros(0, bool), bad1[one]]
        a, wait = np.r_[a, one].astype(int), np.r_[np.full(len(a), e7.n_verify), np.zeros(len(one), int)]
        o = np.argsort(a + wait, kind="stable")
        out.append((a[o], y[o], wait[o]))
    return out


def tile_job(bi, b, e, e7, e17c, e15, e14, run17, law, tol, lim):
    """Reports of the healthy groups; per fault the inferences from its onset to the first report and to the end of the first check that fails, and
    the reports up to that one (E12.8); per error that ends whether it was caught while it lasted (E12.7)."""
    st, w, N, K, e3 = b[0].split(".")[0], e15.window, e15.eval_runs[0] * e15.eval_runs[1], b[3] // e14.m, E123Config()
    nT, nP, tol, L = len(e.t), len(POLICIES), tol[st], lim[st]
    shape = (nT, e.chips, len(FAULTS), nP)
    rec = {"reports": np.zeros((nT, e.chips, nP, K), np.int32), "first": np.full(shape, -1, np.int32), "caught": np.full(shape, -1, np.int32), "verified": np.zeros(shape, np.int32),
           "burst": np.zeros((nT, e.chips, len(BURST_FAULTS), len(BURSTS), 8, nP), bool)}
    for c in range(e.chips):
        A = e124.array(b, bi, c, 1, e17c, e15, e14, run17)
        A.__class__ = e126.Array
        g, s0, ms0 = A.fp["g"], None, None
        r0 = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 4, bi, c]))
        r0.integers(0, e3.period_check, K), r0.integers(0, e3.period_probe), [r0.integers(0, x) for x in e3.bit_windows]
        onset = int(r0.integers(0, 1000))
        rs = np.random.default_rng(np.random.SeedSequence([E125Config().seed_base, 4, bi, c]))
        starts = np.stack([rs.integers(0, 1000 - n + 1, 8) for n in BURSTS_7]) + 1000 * np.arange(8)
        at = np.arange(int(np.random.default_rng(np.random.SeedSequence([E126Config().seed_base, 5, bi, c, T_TEST])).integers(T_TEST // 3)), N, T_TEST // 3)
        i, none = np.arange(len(at)), np.zeros((len(at), 3, A.C + A.K))
        for ti, t in enumerate(e.t):
            i17 = e17c.t.index(t)
            A.rng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 3, bi, c, e3.t.index(t) if t in e3.t else len(e3.t)]))
            k = A.renewed(max(t / 2.0, 1.0), *e123.codes(run17, "use", c, bi, "store", i17, e15.n_learn))
            X, S = e123.codes(run17, "use", c, bi, "use", i17), A.read(t)
            if s0 is None:
                s0, ms0 = [e123.spread_of(k, o) for o in ("none", "p1")], k["all"][P1].copy()
            width = s0[1] * e127.law_factor(law, bi, c, t), s0[1] * float(np.median(np.sqrt(k["all"][P1] / ms0)))
            equal = {p: L["equal"][p, t] for p in ("constant", "sums")}

            def see():
                cs, s, cd, ck, _ = A.healthy(X, S, False)
                u = A.statistics(X, cs, s, k, slice(None))
                far, off = e126.test_reads(A, S, k, none)
                return (u[NONE] / s0[0], u[P1] / width[0], u[P1] / width[1]), A.errors(X, cd, ck, k["kappa"]) ** 2, np.stack([far > L["move"][t], *off])[i % 3, i]
            h = see()

            def follow(v, gg, on):
                cols = e122.cols(A, gg)
                return outcomes([np.where(on, v[0][j][:, gg], h[0][j][:, gg]) for j in range(3)], np.where(on[:, None], v[1][:, cols], h[1][:, cols]), k, cols, L, equal, tol, np.where(on[at], v[2][:, gg], h[2][:, gg]), at, e7, w)
            for gg in range(K):
                rec["reports"][ti, c, :, gg] = [len(a) for a, _, _ in follow(h, gg, np.ones(N, bool))]
            for f in FAULTS + BURST_FAULTS:
                A.fault = f
                v = see()
                A.fault = None
                if f in BURST_FAULTS:
                    for li, n in enumerate(BURSTS):
                        on = np.zeros(N, bool)
                        for a0 in starts[BURSTS_7.index(n)]:
                            on[a0:a0 + n] = True
                        for p, (a, y, _) in enumerate(follow(v, g, on)):
                            rec["burst"][ti, c, BURST_FAULTS.index(f), li, :, p] = [((a[y] >= a0) & (a[y] < a0 + n)).any() for a0 in starts[BURSTS_7.index(n)]]
                    continue
                fi = FAULTS.index(f)
                for p, (a, y, wait) in enumerate(follow(v, g, np.arange(N) >= onset)):
                    new = a >= onset
                    a, y, wait = a[new], y[new], wait[new]
                    if len(a):
                        rec["first"][ti, c, fi, p] = a.min() - onset
                    end = a + wait - onset                                     # the reports are in the order in which their checks end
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
    rec = tile_job(*arg[2:-1]) if kind == "tile" else e127.image_job(*arg[2:-1])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def image_table(run_dir, e, e4, old7, blocks, ids, checks):
    """Whole images without a fault: groups reported, caught by the first check and declared, per image. A record holds the counts of online_p1, band
    and one more policy (images: quarter; half: half); half on the chips 0 to 7 is that of E12.7."""
    su = np.array([blocks[b][0].split(".")[0] for b in ids])
    stages = [s for s in dict.fromkeys(su)]
    W, ck, rows = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0]), np.array([checks[s] for s in stages], float), []
    last = e.image_chips - 1
    for ti, t in enumerate(e.t_images):
        for p, k in (("online_p1", 0), ("band", 1), ("half", 2), ("quarter", 2)):
            f = lambda c, s: (run_dir / "records" / f"{'half' if p == 'half' else 'images'}_{c}_{ti}_{s}.npz") if p != "half" or c == last else old7 / "records" / f"images_{c}_{E127Config().t_images.index(t)}_{s}.npz"  # noqa: E731,B023
            if p == "half" and len(ids) < len(blocks):                        # pipeline check: other images than in E12.7
                continue
            D = np.stack([np.load(f(c, s))["counts"][:, k] for c in range(e.image_chips) for s in range(e4.segments)])                       # parts x tiles x groups x counts
            C = D.sum(axis=0)
            n, row = C[..., 0].sum(axis=1).astype(float), {"policy": p, "t_rel": t, "arrays": e.image_chips * len(ids), "group_inferences": int(C[..., 0].sum()), "groups": int(sum(blocks[b][3] // 16 for b in ids) * e.image_chips)}
            for j, name in ((1, "reported"), (2, "caught"), (3, "declared")):
                x = C[..., j].sum(axis=1).astype(float)
                rate = np.stack([(W * x)[:, su == s].sum(axis=1) / (W * n)[:, su == s].sum(axis=1) for s in stages], axis=1) @ ck
                per = D[..., j].reshape(e.image_chips, e4.segments, len(ids), -1).sum(axis=1)
                row.update({f"{name}_events": int(x.sum()), f"{name}_groups": int((per > 0).sum()), **dict(zip((f"{name}_per_image", f"{name}_per_image_lo", f"{name}_per_image_hi"), e17.interval(rate, e.level)))})
            rows.append(row)
    net14.write_csv(run_dir / "images.csv", rows)
    return rows


def burst_table(run_dir, e, blocks, ids, tiles):
    su, layer = np.array([blocks[b][0].split(".")[0] for b in ids]), [blocks[b][0] for b in ids]
    W, tw, rows, V = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0]), np.array([tiles[n] / layer.count(n) for n in layer]), [], {}
    R = np.stack([np.load(run_dir / "records" / f"tile_{b}.npz")["burst"].mean(axis=(1, 4)) for b in ids])               # tiles x ages x errors x lengths x policies
    for ti, fi, li, pi in np.ndindex(len(e.t), len(BURST_FAULTS), len(BURSTS), len(POLICIES)):
        V[BURST_FAULTS[fi], BURSTS[li], POLICIES[pi], ti] = v = (W * tw * R[:, ti, fi, li, pi]).sum(axis=1) / (W * tw).sum(axis=1)
        rows.append({"fault": BURST_FAULTS[fi], "inferences": BURSTS[li], "policy": POLICIES[pi], "t_rel": e.t[ti], **dict(zip(("caught", "lo", "hi"), e17.interval(v, e.level)))})
    net14.write_csv(run_dir / "bursts.csv", rows)
    return rows, V


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E12.9")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e7, e4, old7, old8 = E129Config(), E127Config(), E124Config(), ROOT / E127_RUN, ROOT / E128_RUN
    p7 = json.loads((old7 / "config.json").read_text(encoding="utf-8"))["plan"]
    runs = {k: ROOT / "results" / k / p7[n] for k, n in (("E17", "e17_run"), ("E17.2", "e17_2_run"), ("E12.3", "e12_3_run"), ("E12.4", "e12_4_run"), ("E12.6", "e12_6_run"))}
    runs["E17.6"] = ROOT / E176_RUN
    e17c, e15, e14 = plan17(runs["E17"])
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    dev, use = J["blocks"]["dev"], J["blocks"]["use"]
    ids = list(range(len(use)))
    if args.smoke:
        first = {}
        for i, b in enumerate(use):
            first.setdefault(b[0].split(".")[0], i)
        ids, e = sorted(first.values()), dataclasses.replace(e, chips=9, t=(1.0, 1e4), t_images=(1e4,), image_chips=1, n_boot=200)
        e4 = dataclasses.replace(e4, images=120, segments=1)
    own = ("E12.9/E12_9_more_arrays.py", "E12.9/E12_9_config.py", "E12.9/E12_9_protocol.md", "E12.9/independent/e129_check.py", "E12.8/E12_8_median_time.py", "E12.8/E12_8_config.py", "E12.7/E12_7_law_width.py", "E12.7/E12_7_config.py",
           "E12.6/E12_6_schedule.py", "E12.6/E12_6_config.py", "E12.5/E12_5_intervals.py", "E12.5/E12_5_config.py", "E12.4/E12_4_continuous.py", "E12.4/E12_4_config.py", "E12.3/E12_3_confirmation.py", "E12.3/E12_3_config.py",
           "E12.2/E12_2_policies.py", "E12.2/E12_2_config.py", "E17.9/E17_9_more_arrays.py", "E17.9/E17_9_config.py", "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py")
    h0 = net14.file_hashes(base_inputs(own) + [runs["E17"] / "limits.csv", runs["E12.3"] / "tolerances.csv", runs["E12.4"] / "tolerances.csv", runs["E12.6"] / "limits.csv", runs["E17.6"] / "config.json", old7 / "config.json", old8 / "limits.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E12.9: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e12_9": dataclasses.asdict(e), "runs": {**{k: v.name for k, v in runs.items()}, "E12.7": old7.name, "E12.8": old8.name}, "policies": POLICIES, "faults": FAULTS, "costly": COSTLY, "burst_faults": BURST_FAULTS,
                                  "bursts": BURSTS, "tiles": ids, "images": e4.images, "segments": e4.segments, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(POLICIES)} policies, {len(e.t)} ages, {len(FAULTS)} faults, {len(BURST_FAULTS)} errors that end, {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    view, law = e179.all_chips(runs, run_dir / "chips")
    lim, zero, tol, quarter = e127.limits(runs["E17"], runs["E12.6"], dev, e17c), e128.zero_limits(runs["E17"]), e126.tolerances(runs["E12.3"], runs["E12.4"]), quarter_limits(runs["E17"], dev, e17c)
    for s in lim:
        lim[s].update(zero=zero[s], equal={}, quarter=quarter[s])
    for t in e.t:
        for (p, s), f in e128.equal_factors(runs["E17.2"], use, lim, t, e.alpha_equal).items():
            lim[s]["equal"][p, t] = f
    net14.write_csv(run_dir / "limits.csv", [{"stage": s, "policy": p, "t_rel": t, "factor": f, **dict(zip(("quarter_sum", "quarter_squares", "quarter_one"), quarter[s]))} for s in lim for (p, t), f in lim[s]["equal"].items()])
    D = e124._D = e127._D = e17.Design(e17c, e14, e15)
    log.info("network ready (%.0f s)", time.perf_counter() - t0)
    common = (e, e7, e17c, e15, e14, view, law, tol, lim)
    pooled([("tile", i, i, use[i], *common, run_dir) for i in ids], e, log, t0, worker)
    e7i, stricter = dataclasses.replace(e7, t_images=e.t_images), {s: {**v, "half": v["quarter"]} for s, v in lim.items()}
    parts = [(c, ti, s) for ti in range(len(e.t_images)) for c in range(e.image_chips) for s in range(e4.segments)]
    job = lambda kind, c, ti, s, L: (kind, f"{c}_{ti}_{s}", c, ti, s, use, ids, e7i, e4, e17c, e15, e14, view, law, tol, L, run_dir)  # noqa: E731
    pooled([job("images", *x, stricter) for x in parts] + [job("half", *x, lim) for x in parts if x[0] == e.image_chips - 1], e, log, t0, worker)
    bad, n, was = [0, 0], [0, 0], [p7["policies"].index(p) for p in ("band", "half", "tests")]
    for b in ids:
        x, y, z = (np.load(d / "records" / f"tile_{b}.npz") for d in (run_dir, old8, old7))
        ti8 = [E129Config().t.index(t) for t in e.t]
        for k in ("reports", "first", "caught", "verified"):
            m = (x[k][:, :4, :7] if k == "reports" else x[k][:, :4, :, :7]) != y[k][ti8]
            bad[0], n[0] = bad[0] + int(m.sum()), n[0] + m.size
        m = x["burst"][:, :4][..., [POLICIES.index(p) for p in ("band", "half", "tests")]] != z["burst"][ti8][:, :, [0, 1]][..., was]
        bad[1], n[1] = bad[1] + int(m.sum()), n[1] + m.size
    if not args.smoke:
        same = [np.load(run_dir / "records" / f"images_{c}_{ti}_{s}.npz")["counts"][:, :2] != np.load(old7 / "records" / f"images_{c}_{e7.t_images.index(e.t_images[ti])}_{s}.npz")["counts"][:, :2] for c, ti, s in parts if c < e7.chips]
        log.info("R0: whole images, chips 0 to 7, counts of online_p1 and band against E12.7: %d of %d differ", sum(int(x.sum()) for x in same), sum(x.size for x in same))
    log.info("R0: chips 0 to 3 against the records of E12.8: %d of %d differ; errors that end against E12.7: %d of %d", bad[0], n[0], bad[1], n[1])
    again, kept = tile_job(ids[0], use[ids[0]], *common), np.load(run_dir / "records" / f"tile_{ids[0]}.npz")
    log.info("R2: first tile computed again, every record equal: %s", all(np.array_equal(v, kept[k_]) for k_, v in again.items()))
    e128.POLICIES = POLICIES
    rows_f, rows_c, prim = e128.tables(run_dir, e, dataclasses.replace(e7, fault_chips=e.chips), use, ids, J["tiles"], J["checks"], {k_: int(np.prod(v)) for k_, v in D.hw.items()}, e15.eval_runs[0] * e15.eval_runs[1])
    rows_b, _ = burst_table(run_dir, e, use, ids, J["tiles"])
    rows_i = image_table(run_dir, e, e4, old7, use, ids, J["checks"])
    for r in rows_c:
        if r["part"] == "network":
            log.info("%s, t/t0 %g: verifications without a fault per group and 1000 inferences %.3f (%.3f to %.3f)", *[v for k_, v in r.items() if k_ not in ("part", "test_reads_per_1000")])
    for r in rows_f:
        if r["t_rel"] == e.t_primary and r["fault"] in COSTLY + ("adc_5_1", "data_line_open", "checksum_line_open"):
            log.info("%s, %s: caught within 100, 1000, 7000 inferences %.3f, %.3f, %.3f; median %s inferences, %s images; verifications %s", r["fault"], r["policy"], r["caught_100"], r["caught_1000"], r["caught_7000"], r["inferences_50"], r["images_50"], r["verifications_if_caught"])
    for r in rows_b:
        if r["t_rel"] == e.t_primary:
            log.info("%s for %d inferences, %s: caught %.3f (%.3f to %.3f)", r["fault"], r["inferences"], r["policy"], r["caught"], r["lo"], r["hi"])
    for r in rows_i:
        log.info("whole images, %s, t/t0 %g: reported per image %.1f (%.1f to %.1f), caught %.2f, declared %d events", r["policy"], r["t_rel"], r["reported_per_image"], r["reported_per_image_lo"], r["reported_per_image_hi"], r["caught_per_image"], r["declared_events"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    shutil.rmtree(run_dir / "chips" / "E17")                                   # links only
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
