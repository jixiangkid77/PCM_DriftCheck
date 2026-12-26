#!/usr/bin/env python3
"""E12.8: median time and number of verifications until a fault is found, for a constant tolerance, the band and test reads, on
the arrays of E12.7.

Run from the project root:

    python experiments/E12.8/E12_8_median_time.py              (full run)
    python experiments/E12.8/E12_8_median_time.py --smoke      (pipeline check: eight tiles, two ages)
    python experiments/E12.8/E12_8_median_time.py --resume results/E12.8/<runstamp>

Outputs per run: results/E12.8/<runstamp>/{config.json, limits.csv, found.csv, cost.csv, primary.csv, records/*.npz},
logs/E12.8/E12.8_<runstamp>.log.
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
import E12_4_continuous as e124  # noqa: E402
from E12_6_config import E126Config  # noqa: E402
import E12_6_schedule as e126  # noqa: E402
from E12_7_config import FAULTS, E127Config  # noqa: E402
import E12_7_law_width as e127  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import OFFSETS as ALL_OFFSETS  # noqa: E402
from E17_config import MAIN_ARM, STAGES  # noqa: E402
from E17_2_config import E172Config  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E12_8_config import COSTLY, E127_RUN, MAIN, POLICIES, E128Config  # noqa: E402

EXP, P1, NONE, T_TEST = "E12.8", ALL_OFFSETS.index("p1"), ALL_OFFSETS.index("none"), e127.T_TEST


def zero_limits(run17):
    """stage -> limits of the two window sums with the centre at zero and the spread per group (E17)."""
    with open(run17 / "limits.csv", newline="", encoding="utf-8") as fh:
        return {r["stage"]: (float(r["running_sum"]), float(r["sum_of_squares"])) for r in csv.DictReader(fh) if (r["arm"], r["rule"], r["limits"]) == (MAIN_ARM, "none_shrunk", "stage")}


def equal_factors(run172, blocks, lim, t, alpha):
    """(policy, stage) -> factor on both limits at which the share alpha of the healthy windows of E17.2 is reported at the age t."""
    out, ti, st = {}, E172Config().t.index(t), np.array([b[0].split(".")[0] for b in blocks])
    for s in dict.fromkeys(st):
        v = {"constant": [], "sums": []}
        for b in np.nonzero(st == s)[0]:
            r = np.load(run172 / "records" / f"tile_{b}.npz")
            for p, o, L in (("constant", 0, lim[s]["zero"]), ("sums", 1, lim[s]["full"])):
                x, f = r["healthy"][o, ti][..., :2].astype(float), (1.0 / r["rho"][1, 1, ti] if o else np.ones(r["healthy"].shape[2]))[:, None, None]
                v[p].append(np.maximum(x[..., 0] * f / L[0], np.sqrt(x[..., 1] / L[1]) * f).ravel())
        out.update({(p, s): float(np.quantile(np.concatenate(x), 1.0 - alpha, method="inverted_cdf")) for p, x in v.items()})
    return out


def outcomes(z, E2, k, cols, lim, equal, tol, flags, at, e, w):
    """Per policy the inferences of the reports, whether the first check fails and how long it takes, in the order of time.
    z: statistic with the centre at zero over the width of t0, and with the probe over that of the law."""
    ch, bad1, out = e124.Checks(E2, k["e"][cols]), (np.sqrt(E2) > tol["one"] * k["e"][cols]).any(axis=1), []
    by = lambda L, f: (L[0] * f, L[1] * f * f)  # noqa: E731
    for v, L in ((z[0], lim["zero"]), (z[1], lim["full"][:2]), (z[0], by(lim["zero"], equal["constant"])), (z[1], by(lim["full"], equal["sums"])), (z[1], lim["full"]), (z[1], lim["half"]), (None, None)):
        one = np.zeros(0, int)
        if v is None:
            a = at[flags]
        else:
            a = e122.first_reports(v[:len(v) // w * w, None], L[:2], w)
            a = a[a >= 0]
            one = np.nonzero(np.abs(v) > L[2])[0] if len(L) > 2 else one
        y = np.r_[ch.fail(a, e.n_verify, tol["many"]) if len(a) else np.zeros(0, bool), bad1[one]]
        a, wait = np.r_[a, one].astype(int), np.r_[np.full(len(a), e.n_verify), np.zeros(len(one), int)]
        o = np.argsort(a + wait, kind="stable")
        out.append((a[o], y[o], wait[o]))
    return out


def tile_job(bi, b, e, e7, e17c, e15, e14, run17, run172, tol, lim):
    """E12.7's arrays: reports of the healthy groups; per fault the inferences from its onset to the first report and to the end of the
    first check that fails, and the reports from the onset up to that one, or within the last horizon if none fails until then."""
    st, w, N, K, e3 = b[0].split(".")[0], e15.window, e15.eval_runs[0] * e15.eval_runs[1], b[3] // e14.m, E123Config()
    nT, nP, tol, L = len(e.t), len(POLICIES), tol[st], lim[st]
    shape = (nT, e7.fault_chips, len(FAULTS), nP)
    rec = {"reports": np.zeros((nT, e7.fault_chips, nP, K), np.int32), "first": np.full(shape, -1, np.int32), "caught": np.full(shape, -1, np.int32), "verified": np.zeros(shape, np.int32)}
    for c in range(e7.fault_chips):
        A = e124.array(b, bi, c, 1, e17c, e15, e14, run17)
        A.__class__ = e126.Array
        g, s0 = A.fp["g"], None
        r0 = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 4, bi, c]))
        r0.integers(0, e3.period_check, K), r0.integers(0, e3.period_probe), [r0.integers(0, x) for x in e3.bit_windows]
        onset = int(r0.integers(0, 1000))
        at = np.arange(int(np.random.default_rng(np.random.SeedSequence([E126Config().seed_base, 5, bi, c, T_TEST])).integers(T_TEST // 3)), N, T_TEST // 3)
        i, none = np.arange(len(at)), np.zeros((len(at), 3, A.C + A.K))
        for ti, t in enumerate(e.t):
            i17 = e17c.t.index(t)
            A.rng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 3, bi, c, e3.t.index(t) if t in e3.t else len(e3.t)]))
            k = A.renewed(max(t / 2.0, 1.0), *e123.codes(run17, "use", c, bi, "store", i17, e15.n_learn))
            X, S = e123.codes(run17, "use", c, bi, "use", i17), A.read(t)
            s0 = [e123.spread_of(k, o) for o in ("none", "p1")] if s0 is None else s0
            law, equal = s0[1] * e127.law_factor(run172, bi, c, t), {p: L["equal"][p, t] for p in ("constant", "sums")}

            def see():
                cs, s, cd, ck, _ = A.healthy(X, S, False)
                u = A.statistics(X, cs, s, k, slice(None))
                far, off = e126.test_reads(A, S, k, none)
                return (u[NONE] / s0[0], u[P1] / law), A.errors(X, cd, ck, k["kappa"]) ** 2, np.stack([far > L["move"][t], *off])[i % 3, i]
            h = see()

            def follow(v, gg, on):
                cols = e122.cols(A, gg)
                return outcomes([np.where(on, v[0][j][:, gg], h[0][j][:, gg]) for j in (0, 1)], np.where(on[:, None], v[1][:, cols], h[1][:, cols]), k, cols, L, equal, tol, np.where(on[at], v[2][:, gg], h[2][:, gg]), at, e7, w)
            for gg in range(K):
                rec["reports"][ti, c, :, gg] = [len(a) for a, _, _ in follow(h, gg, np.ones(N, bool))]
            for fi, f in enumerate(FAULTS):
                A.fault = f
                v = see()
                A.fault = None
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
    i, run_dir = arg[0], arg[-1]
    out = run_dir / "records" / f"tile_{i}.npz"
    if out.exists():
        return f"tile_{i}", 0.0
    t0 = time.perf_counter()
    rec = tile_job(*arg[1:-1])
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"tile_{i}", time.perf_counter() - t0


def tables(run_dir, e, e7, blocks, ids, tiles, checks, positions, N):
    su, layer = np.array([blocks[b][0].split(".")[0] for b in ids]), [blocks[b][0] for b in ids]
    stages = [s for s in STAGES if s in set(su)]
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in ids]
    tw, ck = np.array([tiles[n] / layer.count(n) for n in layer]), np.array([checks[s] for s in stages], float)
    ck, nc = ck / ck.sum(), e7.fault_chips
    own = np.repeat(np.arange(len(ids)), nc)
    by_tiles = lambda v: (W * v * tw).sum(axis=1) / (W * tw).sum(axis=1)  # noqa: E731
    val = lambda name, v: dict(zip((name, f"{name}_lo", f"{name}_hi"), e17.interval(v, e.level)))  # noqa: E731
    per_image = np.repeat([positions[n] for n in layer], nc)                  # output positions of the layer per image

    def quantile(x, q):
        """Weighted quantile of the arrays; one that is not reached within the last horizon is given as such."""
        v = e17.weighted_quantile(x, own, W * tw, q)
        return dict(zip(("", "_lo", "_hi"), (f">{e.horizon[-1]}" if not np.isfinite(z) else float(z) for z in (v[0], *np.quantile(v[1:], [(1 - e.level) / 2, (1 + e.level) / 2], method="nearest")))))
    rows_f, rows_c, V = [], [], {}
    groups = [(f, [FAULTS.index(f)]) for f in FAULTS] + [("costly", [FAULTS.index(f) for f in COSTLY])]
    for ti, pi in np.ndindex(len(e.t), len(POLICIES)):
        key = {"policy": POLICIES[pi], "t_rel": e.t[ti]}
        x = np.array([r["reports"][ti, :, pi].mean() * 1000.0 / N for r in R])
        by_stage = np.stack([(W * x)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1)
        V["cost", POLICIES[pi], ti] = by_stage @ ck
        for part, v in [("network", V["cost", POLICIES[pi], ti])] + [(s, by_stage[:, i]) for i, s in enumerate(stages)]:
            rows_c.append({**key, "part": part, **val("verifications_per_group_and_1000", v), "test_reads_per_1000": 1000.0 / (T_TEST // 3) if POLICIES[pi] == "tests" else 0.0})
        for name, fi in groups:
            caught, first, n = (np.stack([r[k][ti][:, fi, pi] for r in R]) for k in ("caught", "first", "verified"))                      # tiles x chips x faults
            row = {"fault": name, **key, "arrays": int(caught.size)}
            for h in e.horizon:
                V["found", name, h, POLICIES[pi], ti] = by_tiles(((caught >= 0) & (caught <= h)).mean(axis=(1, 2)))
                row.update(val(f"caught_{h}", V["found", name, h, POLICIES[pi], ti]))
            if len(fi) == 1:
                t_c = np.where((caught >= 0) & (caught <= e.horizon[-1]), caught, np.inf).ravel()
                t_1 = np.where((first >= 0) & (first <= e.horizon[-1]), first, np.inf).ravel()
                for label, v in (("inferences", t_c), ("images", t_c / per_image), ("first_report", t_1)):
                    for q in e.quantiles:
                        row.update({f"{label}_{100 * q:g}{k}": z for k, z in quantile(v, q).items()})
                ok = np.isfinite(t_c).reshape(caught.shape)
                for q in e.quantiles:                                          # over all faults: more than any number for one that is not caught
                    v = e17.weighted_quantile(np.where(ok, n, np.inf).ravel(), own, W * tw, q)[0]
                    row[f"verifications_{100 * q:g}"] = float(v) if np.isfinite(v) else "not caught"
                for label, i in (("verifications_if_caught", ok), ("verifications_if_not", ~ok)):
                    row.update(dict(zip((label, f"{label}_lo", f"{label}_hi"), _ratio(W, tw, (n * i).sum(axis=(1, 2)), i.sum(axis=(1, 2)), e.level))))
                row["most_verifications"] = int(n.max())
            rows_f.append(row)
    i = e.t.index(e.t_primary)
    F = lambda name, h, p: V["found", name, h, p, i]  # noqa: E731
    at = f"t/t0 = {e.t_primary:g}"
    claims = [(f"bit 7 at 0 and bit 6 at 1 caught within 100 inferences at 1 % of the healthy windows, {MAIN} minus constant, {at}", F("costly", 100, f"{MAIN}_equal") - F("costly", 100, "constant_equal")),
              (f"data line open caught within 1000 inferences at 1 % of the healthy windows, {MAIN} minus constant, {at}", F("data_line_open", 1000, f"{MAIN}_equal") - F("data_line_open", 1000, "constant_equal")),
              (f"bit 7 at 0 and bit 6 at 1 caught within 100 inferences, limits of t0, {MAIN} minus tests, {at}", F("costly", 100, MAIN) - F("costly", 100, "tests")),
              (f"verifications without a fault per group and 1000 inferences, limits of t0, {MAIN} minus constant, {at}", V["cost", MAIN, i] - V["cost", "constant", i])]
    p_, prim = [e17.p_value(np.round(v, 9)) for _, v in claims], []
    for j, ((what, v), a, b) in enumerate(zip(claims, p_, net14.holm(p_))):
        m, lo, hi = e17.interval(v, e.level)
        prim.append({"id": f"P{j + 1}", "claim": what, "estimate": m, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    cols = list(dict.fromkeys(k for r in rows_f for k in r))
    for name, rows in (("found", [{k: r.get(k, "") for k in cols} for r in rows_f]), ("cost", rows_c), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_f, rows_c, prim


def _ratio(W, tw, a, b, level):
    """Mean number of verifications of the faults of one kind, caught or not, tiles weighted; empty if there is none."""
    n = (W * tw * b).sum(axis=1)
    if n[0] == 0:
        return "", "", ""
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (W * tw * a).sum(axis=1) / n
    return float(v[0]), *(float(x) for x in np.nanquantile(v[1:], [(1 - level) / 2, (1 + level) / 2]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E12.8")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e7, old = E128Config(), E127Config(), ROOT / E127_RUN
    p7 = json.loads((old / "config.json").read_text(encoding="utf-8"))["plan"]
    runs = {k: ROOT / "results" / k / p7[n] for k, n in (("E17", "e17_run"), ("E17.2", "e17_2_run"), ("E12.3", "e12_3_run"), ("E12.4", "e12_4_run"), ("E12.6", "e12_6_run"))}
    e17c, e15, e14 = plan17(runs["E17"])
    J = json.loads((runs["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    dev, use = J["blocks"]["dev"], J["blocks"]["use"]
    ids = list(range(len(use)))
    if args.smoke:
        first = {}
        for i, b in enumerate(use):
            first.setdefault(b[0].split(".")[0], []).append(i)
        ids, e = sorted(i for v in first.values() for i in v[:2]), dataclasses.replace(e, seed_base=20261339, t=(1.0, 1e4), n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E12.8/E12_8_median_time.py", "E12.8/E12_8_config.py", "E12.8/E12_8_protocol.md", "E12.8/independent/e128_check.py", "E12.7/E12_7_law_width.py", "E12.7/E12_7_config.py",
                                        "E12.6/E12_6_schedule.py", "E12.6/E12_6_config.py", "E12.5/E12_5_intervals.py", "E12.5/E12_5_config.py", "E12.4/E12_4_continuous.py", "E12.4/E12_4_config.py",
                                        "E12.3/E12_3_confirmation.py", "E12.3/E12_3_config.py", "E12.2/E12_2_policies.py", "E12.2/E12_2_config.py", "E17.2/E17_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py"))
                           + [runs["E17"] / "limits.csv", runs["E12.3"] / "tolerances.csv", runs["E12.4"] / "tolerances.csv", runs["E12.6"] / "limits.csv", old / "limits.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E12.8: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e12_8": dataclasses.asdict(e), "runs": {**{k: v.name for k, v in runs.items()}, "E12.7": old.name}, "policies": POLICIES, "faults": FAULTS, "costly": COSTLY, "tiles": ids, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(POLICIES)} policies, {len(e.t)} ages, {len(FAULTS)} faults")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    lim, zero, tol = e127.limits(runs["E17"], runs["E12.6"], dev, e17c), zero_limits(runs["E17"]), e126.tolerances(runs["E12.3"], runs["E12.4"])
    for s in lim:
        lim[s].update(zero=zero[s], equal={})
    for t in e.t:
        for (p, s), f in equal_factors(runs["E17.2"], use, lim, t, e.alpha_equal).items():
            lim[s]["equal"][p, t] = f
    net14.write_csv(run_dir / "limits.csv", [{"stage": s, "policy": p, "t_rel": t, "factor": f} for s in lim for (p, t), f in lim[s]["equal"].items()])
    D = e124._D = e17.Design(e17c, e14, e15)
    log.info("network ready (%.0f s)", time.perf_counter() - t0)
    common = (e, e7, e17c, e15, e14, runs["E17"], runs["E17.2"], tol, lim)
    pooled([(i, i, use[i], *common, run_dir) for i in ids], e, log, t0, worker)
    bad = n = 0
    new, was, ti7 = [POLICIES.index(p) for p in ("band", "half", "tests")], [p7["policies"].index(p) for p in ("band", "half", "tests")], [e7.t.index(t) for t in e.t]
    for b in ids:
        x, y = np.load(run_dir / "records" / f"tile_{b}.npz"), np.load(old / "records" / f"tile_{b}.npz")
        bad, n = bad + int((x["caught"][..., new] != y["t_caught"][ti7][..., was]).sum()), n + x["caught"][..., new].size
        a = y["reports"][ti7][:, :e7.fault_chips][:, :, was].sum(axis=-1)
        bad, n = bad + int((x["reports"][:, :, new] != a).sum()), n + a.size
    log.info("R0: times and reports of band, half and tests equal those of E12.7: %d of %d differ", bad, n)
    again, kept = tile_job(ids[0], use[ids[0]], *common), np.load(run_dir / "records" / f"tile_{ids[0]}.npz")
    log.info("R2: first tile computed again, every record equal: %s", all(np.array_equal(v, kept[k_]) for k_, v in again.items()))
    rows_f, rows_c, prim = tables(run_dir, e, e7, use, ids, J["tiles"], J["checks"], {k_: int(np.prod(v)) for k_, v in D.hw.items()}, e15.eval_runs[0] * e15.eval_runs[1])
    for r in rows_c:
        if r["part"] == "network":
            log.info("%s, t/t0 %g: verifications without a fault per group and 1000 inferences %.3f (%.3f to %.3f)", *[v for k_, v in r.items() if k_ not in ("part", "test_reads_per_1000")])
    for r in rows_f:
        if r["t_rel"] == e.t_primary and r["fault"] in COSTLY + ("adc_5_1", "data_line_open", "checksum_line_open"):
            log.info("%s, %s: caught within 100, 1000, 7000 inferences %.3f, %.3f, %.3f; median %s inferences, %s images; verifications %s", r["fault"], r["policy"], r["caught_100"], r["caught_1000"], r["caught_7000"], r["inferences_50"], r["images_50"], r["verifications_if_caught"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k_ for k_ in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
