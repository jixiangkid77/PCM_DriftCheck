#!/usr/bin/env python3
"""E12.5: how often an array has to be tested to find a fault as fast as a checksum does, and which errors only a checksum
finds.

Run from the project root:

    python experiments/E12.5/E12_5_intervals.py              (full run)
    python experiments/E12.5/E12_5_intervals.py --smoke      (pipeline check, on a smoke run of E17)
    python experiments/E12.5/E12_5_intervals.py --resume results/E12.5/<runstamp>

Needs the runs of E17 (files in partial/), E12.3 and E12.4. Outputs per run: results/E12.5/<runstamp>/{config.json, cost.csv,
found.csv, bursts.csv, primary.csv, records/*.npz}, logs/E12.5/E12.5_<runstamp>.log.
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
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, pooled, start  # noqa: E402
from E15_config import OFFSETS as ALL_OFFSETS  # noqa: E402
from E17_config import STAGES  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E12_5_config import BURST_FAULTS, BURSTS, E123_RUN, E124_RUN, E17_RUN, FAULTS, INTERVALS, POLICIES, RULES, E125Config  # noqa: E402

EXP = "E12.5"
OFFSET = {"p1_shrunk": "p1", "dig_p1_shrunk": "dig_p1"}
_D = None


class Array(e123.Array):
    """E12.3's array with an inverted bit in a data converter."""

    def convert(self, X, S, white, z):
        f = self.fault
        if f is None or not f.startswith("flip_"):
            return super().convert(X, S, white, z)
        self.fault = None
        cd, ck = super().convert(X, S, white, z)
        self.fault = f
        a = self.fp["g"] * self.m + self.fp["j1"]
        u = (cd[:, a] & 255) ^ (1 << int(f[5]))
        cd[:, a] = np.where(u > 127, u - 256, u)
        return cd, ck


def limits3(run17):
    """(rule, stage) -> E17's limits per stage: running sum, sum of squares, one inference."""
    with open(run17 / "limits.csv", newline="", encoding="utf-8") as fh:
        return {(r["rule"], r["stage"]): tuple(float(r[c]) for c in ("running_sum", "sum_of_squares", "one_inference"))
                for r in csv.DictReader(fh) if (r["arm"], r["limits"]) == (e17.MAIN_ARM, "stage") and r["rule"] in RULES}


def tolerances(run123, run124):
    out = {}
    for run, keys in ((run123, ("one", "many")), (run124, ("move",))):
        with open(run / "tolerances.csv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.setdefault(r["stage"], {}).update({k: float(r[k]) for k in keys})
    return out


class View:
    """What the policies see of the array in one read state, with its present fault."""

    def __init__(self, A, X, S, k, tol):
        cs, s, cd, ck, _ = A.healthy(X, S, False)
        u = A.statistics(X, cs, s, k, slice(None))
        self.z = {r: u[ALL_OFFSETS.index(OFFSET[r])] / e123.spread_of(k, OFFSET[r]) for r in RULES}
        self.E2 = A.errors(X, cd, ck, k["kappa"]) ** 2
        move, ref = e124.tests(A, S, k)
        if A.fault is not None and A.fault.startswith("flip_"):               # the references see the inverted bit
            ref[A.fp["g"]] = 1 << int(A.fault[5])
        self.flag = (move > tol["move"]) | (ref > E124Config().reference_steps)


def outcome(zs, E2, flags, e_ref, lim, tol, reads, e, w):
    """Per policy the inferences of the reports, whether each is caught, and how many inferences its check takes. zs: z of every rule (n); E2: squared errors of the
    17 columns (n x 17); flags: whether a test at an inference reports the group (n)."""
    ch, bad1, out = e124.Checks(E2, e_ref), (np.sqrt(E2) > tol["one"] * e_ref).any(axis=1), []
    checked = lambda a: ch.fail(a, e.n_verify, tol["many"]) if len(a) else np.zeros(0, bool)  # noqa: E731
    for r in RULES:
        a = e122.first_reports(zs[r][:, None], lim[r][:2], w)
        a = a[a >= 0]
        y, i = checked(a), np.nonzero(np.abs(zs[r]) > lim[r][2])[0]
        out += [(a, y, np.full(len(a), e.n_verify)), (np.r_[a, i], np.r_[y, bad1[i]], np.r_[np.full(len(a), e.n_verify), np.zeros(len(i), int)])]
    for x in reads:
        a = x[flags[x]]
        out.append((a, checked(a), np.full(len(a), e.n_verify)))
    return out


def tile_job(bi, b, e, e17c, e15, e14, run17, tol, lim):
    e3, e4, st, w = E123Config(), E124Config(), b[0].split(".")[0], e15.window
    if e17c.t == (1.0, 1e4):                                                  # a smoke run
        e3, e4 = dataclasses.replace(e3, seed_base=20261249, t=(1.0, 1e4)), dataclasses.replace(e4, seed_base=20261249)
    N, K, nT, nP = e15.eval_runs[0] * e15.eval_runs[1], b[3] // e14.m, len(e.t), len(POLICIES)
    tol, lim = tol[st], {r: lim[r, st] for r in RULES}
    rec = {"reports": np.zeros((nT, e.chips, nP, K, 2), np.int32), "caught": np.zeros((nT, e.chips, nP, K), np.int32),
           "t_caught": np.full((nT, e.fault_chips, len(FAULTS), nP), -1, np.int32),
           "burst": np.zeros((nT, e.fault_chips, len(BURST_FAULTS), len(BURSTS), 8, nP), bool)}
    for c in range(e.chips):
        A = e124.array(b, bi, c, 1, e17c, e15, e14, run17)
        A.__class__ = Array
        g = A.fp["g"]
        r0 = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 4, bi, c]))      # E12.3's draws, in its order
        r0.integers(0, e3.period_check, K), r0.integers(0, e3.period_probe), [r0.integers(0, x) for x in e3.bit_windows]
        onset = int(r0.integers(0, 1000))
        rs = np.random.default_rng(np.random.SeedSequence([e.seed_base, 4, bi, c]))
        starts = np.stack([rs.integers(0, 1000 - L + 1, 8) for L in BURSTS]) + 1000 * np.arange(8)
        first = [int(np.random.default_rng(np.random.SeedSequence([e4.seed_base, 5, bi, c] if T == e4.period_tests else [e.seed_base, 5, bi, c, T])).integers(T))
                 for T in INTERVALS]
        reads = [np.arange(a, N, T) for a, T in zip(first, INTERVALS)]
        for ti, t in enumerate(e.t):
            i17 = e17c.t.index(t)
            A.rng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, 3, bi, c, e3.t.index(t)]))
            k = A.renewed(max(t / 2.0, 1.0), *e123.codes(run17, "use", c, bi, "store", i17, e15.n_learn))
            X, S = e123.codes(run17, "use", c, bi, "use", i17), A.read(t)

            def play(v, gg, on=None, v0=None):
                """Outcome of group gg from the view v, from v0 where the fault is not there."""
                cols, y = e122.cols(A, gg), np.ones(N, bool) if on is None else on
                v0 = v if v0 is None else v0
                return outcome({r: np.where(y, v.z[r][:, gg], v0.z[r][:, gg]) for r in RULES}, np.where(y[:, None], v.E2[:, cols], v0.E2[:, cols]),
                               np.where(y, v.flag[gg], v0.flag[gg]), k["e"][cols], lim, tol, reads, e, w)
            h = View(A, X, S, k, tol)
            for gg in range(K):
                for p, (a, y, wait) in enumerate(play(h, gg)):                # reports checked on n_verify inferences and on one
                    rec["reports"][ti, c, p, gg], rec["caught"][ti, c, p, gg] = ((wait > 0).sum(), (wait == 0).sum()), y.sum()
            if c >= e.fault_chips:
                continue
            for f in dict.fromkeys(FAULTS + BURST_FAULTS):
                A.fault = f
                v = View(A, X, S, k, tol)
                A.fault = None
                if f in FAULTS:
                    for p, (a, y, wait) in enumerate(play(v, g, np.arange(N) >= onset, h)):
                        x = (a + wait)[(a >= onset) & y]
                        if len(x):
                            rec["t_caught"][ti, c, FAULTS.index(f), p] = x.min() - onset
                if f in BURST_FAULTS:
                    for li, L in enumerate(BURSTS):
                        on = np.zeros(N, bool)
                        for s0 in starts[li]:
                            on[s0:s0 + L] = True
                        for p, (a, y, _) in enumerate(play(v, g, on, h)):
                            x = a[y]
                            rec["burst"][ti, c, BURST_FAULTS.index(f), li, :, p] = [((x >= s0) & (x < s0 + L)).any() for s0 in starts[li]]
    return rec


def worker(arg):
    _, i, b, e, e17c, e15, e14, run17, run_dir, tol, lim = arg
    out = Path(run_dir) / "records" / f"tile_{i}.npz"
    if out.exists():
        return f"tile_{i}", 0.0
    t0 = time.perf_counter()
    rec = tile_job(i, b, e, e17c, e15, e14, Path(run17), tol, lim)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"tile_{i}", time.perf_counter() - t0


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
    for ti, t in enumerate(e.t):
        for pi, p in enumerate(POLICIES):
            n8, n1, y = (per_check(np.array([v.mean() / N for v in x])) for x in
                         ([r["reports"][ti, :, pi, :, 0] for r in R], [r["reports"][ti, :, pi, :, 1] for r in R], [r["caught"][ti, :, pi] for r in R]))
            rep, got = e17.interval((n8 + n1) @ ck, e.level), e17.interval(y @ ck, e.level)
            T = int(p[6:]) if p.startswith("tests") else 0
            rows_c.append({"policy": p, "t_rel": t, "conversions_per_group_and_inference": 1.0 if p.startswith("online") else 48.0 / T if T else 0.0,
                           "products_per_group_and_inference": (3.0 if p.startswith("online") else 131.0 if not T else 0.0)
                           + float((n8[0] * e.n_verify + n1[0]) @ ck / ck.sum()) * 17 * 128,
                           "reported_per_image": rep[0], "reported_per_image_lo": rep[1], "reported_per_image_hi": rep[2],
                           "caught_per_image": got[0], "caught_per_image_lo": got[1], "caught_per_image_hi": got[2]})
        for fi, f in enumerate(FAULTS):
            for pi, p in enumerate(POLICIES):
                x, row = np.stack([r["t_caught"][ti, :, fi, pi] for r in R]), {"fault": f, "policy": p, "t_rel": t}
                for h in e.horizon:
                    V["caught", f, p, h, ti] = by_tiles(((x >= 0) & (x <= h)).mean(axis=1))
                    row[f"caught_{h}"], row[f"caught_{h}_lo"], row[f"caught_{h}_hi"] = e17.interval(V["caught", f, p, h, ti], e.level)
                rows_f.append(row)
        for fi, f in enumerate(BURST_FAULTS):
            for li, L in enumerate(BURSTS):
                for pi, p in enumerate(POLICIES):
                    V["burst", f, p, L, ti] = by_tiles(np.array([r["burst"][ti, :, fi, li, :, pi].mean() for r in R]))
                    m, lo, hi = e17.interval(V["burst", f, p, L, ti], e.level)
                    rows_b.append({"fault": f, "inferences": L, "policy": p, "t_rel": t, "caught": m, "lo": lo, "hi": hi})
    i, at = e.t.index(e.t_primary), f"t/t0 = {e.t_primary:g}"
    d = lambda kind, f, a, b, h: (f"{f} {'caught within' if kind == 'caught' else 'present for'} {h} inferences, {a} minus {b}, {at}",      # noqa: E731
                                  V[kind, f, a, h, i] - V[kind, f, b, h, i])
    claims = [d("caught", "data_line_open", "tests_48", "online_p1", 100), d("caught", "adc_6_1", "tests_48", "online_p1", 100),
              d("caught", "adc_7_1", "tests_48", "online_p1", 100), d("burst", "flip_7", "online_1", "tests_48", 10),
              d("burst", "flip_7", "online_1", "tests_12", 10), d("burst", "flip_6", "online_1", "tests_48", 20), d("burst", "data_line_open", "tests_48", "online_1", 50)]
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
    ap.add_argument("--out", default="results/E12.5")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17, run123, run124 = E125Config(), (ROOT / args.e17).resolve(), ROOT / E123_RUN, ROOT / E124_RUN
    e17c, e15, e14 = plan17(run17)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261249, t=(1.0, 1e4), chips=1, fault_chips=1, n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E12.5/E12_5_intervals.py", "E12.5/E12_5_config.py", "E12.5/E12_5_protocol.md", "E12.5/independent/e125_check.py",
                                        "E12.4/E12_4_continuous.py", "E12.4/E12_4_config.py", "E12.3/E12_3_confirmation.py", "E12.3/E12_3_config.py",
                                        "E12.2/E12_2_policies.py", "E12.2/E12_2_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py"))
                           + [run17 / "limits.csv", run123 / "tolerances.csv", run124 / "tolerances.csv"])
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E12.5: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e12_5": dataclasses.asdict(e), "e17_run": run17.name, "e12_3_run": run123.name, "e12_4_run": run124.name, "policies": POLICIES,
                                  "intervals": INTERVALS, "references": REFERENCES, "faults": FAULTS, "bursts": BURSTS, "burst_faults": BURST_FAULTS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(POLICIES)} policies, {len(e.t)} ages, {len(FAULTS)} faults, {len(BURST_FAULTS)} x {len(BURSTS)} errors that end")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use, lim, tol = J["blocks"]["use"], limits3(run17), tolerances(run123, run124)
    e124._D = e17.Design(e17c, e14, e15)
    pooled([("tile", i, b, e, e17c, e15, e14, str(run17), str(run_dir), tol, lim) for i, b in enumerate(use)], e, log, t0, worker)
    if not args.smoke:
        bad = tot = 0
        for b in range(len(use)):
            x, y = np.load(run_dir / "records" / f"tile_{b}.npz")["t_caught"], np.load(run124 / "records" / f"fault_{b}.npz")["t_caught"]
            for p, q in (("online_p1", 0), ("tests_100", 1)):
                a = x[..., POLICIES.index(p)]
                tot, bad = tot + a.size, bad + int((a != y[..., q]).sum())
        log.info("R0: inference at which online_p1 and tests_100 catch a fault equals E12.4's: %d cases, %d differ", tot, bad)
    rows_c, prim = tables(run_dir, e, e15, use, J["tiles"], J["checks"])
    again, old = tile_job(0, use[0], e, e17c, e15, e14, run17, tol, lim), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in rows_c:
        log.info("%s, t/t0 %g: %.3f conversions, %.1f products per group and inference, healthy groups per image reported %.1f, caught %.2f", *list(r.values())[:5], r["caught_per_image"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
