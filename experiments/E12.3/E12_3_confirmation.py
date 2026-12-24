#!/usr/bin/env python3
"""E12.3: time until a fault is caught and until it is declared, false declarations and products of the rule of
E17, of column checks at regular intervals, of probe reads and of monitors of the converter bits, in the
running network.

Run from the project root:

    python experiments/E12.3/E12_3_confirmation.py              (full run)
    python experiments/E12.3/E12_3_confirmation.py --smoke      (pipeline check, on the tiles and chips of the limits)
    python experiments/E12.3/E12_3_confirmation.py --resume results/E12.3/<runstamp>

Needs the run of E17 with its files in partial/. Outputs per run: results/E12.3/<runstamp>/{config.json,
tolerances.csv, healthy.csv, found.csv, bursts.csv, primary.csv, records/*.npz}, logs/E12.3/E12.3_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
import pcm_drift  # noqa: E402
from pcm_drift import io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from E3_1_backtest_scale import LIB_MODULES  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E14_config import E14Config  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import RENEWAL, E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E15_config import OFFSETS as ALL_OFFSETS, E15Config  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
import E12_2_policies as e122  # noqa: E402
from E17_config import ARMS, MAIN_ARM, STAGES, E17Config  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E12_3_config import BURST_FAULTS, BURSTS, E17_RUN, FAULTS, MAIN, POLICIES, RENEWAL_LIMITS, E123Config  # noqa: E402

EXP = "E12.3"
BITS = (7, 6, 5, 4)
CORR = {a[0]: a[2] for a in ARMS}[MAIN_ARM]
RULE = {"online_p1": ("p1", "p1_shrunk"), "online_dig": ("dig_p1", "dig_p1_shrunk")}
P = {p: i for i, p in enumerate(POLICIES)}


class Array(e17.Array, e122.Array):
    """E17's array with E12.2's recomputation of the columns."""

    def renewed(self, t, Xl, Xt):
        self.corr, self.first, self.renewing = CORR, None, True
        try:
            k = super().renewed(t, Xl, Xt)
        finally:
            self.first, self.renewing = None, False
        k["all"] = self.last_test
        return k

    def renew(self, *a):
        k = super().renew(*a)
        self.last_test = self.last.copy()                                     # mean square of every statistic per group
        return k


def spread_of(k, offset):
    ms = k["all"][ALL_OFFSETS.index(offset)]
    return np.sqrt(0.5 * (ms.mean() + ms))


def codes(run17, kind, chip, bi, part, ti, n_learn=None):
    X = np.load(run17 / "partial" / f"{kind}_{chip}.npz")[f"{part}_{ti}_{bi}"] / 255.0
    return X if n_learn is None else (X[:n_learn], X[n_learn:])


def make(D, b, bi, chip, si, e15, e14, run17, seed17):
    """The array of tile b on a chip of E17 and, for the evaluation, E17's fault sites."""
    Wb = D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
    Xd = np.load(run17 / "partial" / "design.npz")[f"{'use' if si else 'dev'}{bi}"] / 255.0
    A = Array(Wb, Xd, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([seed17, 1, si, bi, chip]))
    A.rngs = None
    A.fp = e142m.sites(bi, chip, A.R, A.K, A.m, dataclasses.replace(E151Config(), seed_base=seed17), dataclasses.replace(E142Config(), seed_base=seed17))
    return A


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def still(cd, w, K, m):
    """Per window, bit and data column whether the bit kept one value (windows x bits x C)."""
    B = np.stack([(cd >> b) & 1 for b in BITS], axis=1).reshape(-1, w, len(BITS), cd.shape[1])
    return B.min(axis=1) == B.max(axis=1)


def dev_job(bi, b, D, e, e17c, e15, e14, run17):
    """Healthy development arrays at t0: errors of a check on one and on n_verify inferences, and per window the largest
    rarer share of a bit that kept its value."""
    one, many, bits = [], [], [[], []]
    for c in range(e17c.dev_chips):
        A = make(D, b, bi, c, 0, e15, e14, run17, e17c.seed_base)
        A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, bi, c]))
        k = A.renewed(1.0, *codes(run17, "dev", c, bi, "store", 0, e15.n_learn))
        X = codes(run17, "dev", c, bi, "use", 0)
        cd, ck = A.convert(X, A.read(1.0), False, None)
        r = A.errors(X, cd, ck, k["kappa"]) / k["e"]
        one.append(A.by_group(np.abs(r)).ravel())
        many.append(A.by_group(np.sqrt((r ** 2).reshape(-1, e.n_verify, r.shape[1]).mean(axis=1))).ravel())
        rare = np.minimum(k["ones"], 1.0 - k["ones"])
        for i, w in enumerate(e.bit_windows):
            v = np.where(still(cd, w, A.K, A.m), rare[None], -1.0).max(axis=1)
            bits[i].append(v.reshape(len(v), A.K, A.m).max(axis=2).ravel())
    return {"one": np.concatenate(one).astype(np.float32), "many": np.concatenate(many).astype(np.float32),
            **{f"bits_{w}": np.concatenate(bits[i]) for i, w in enumerate(e.bit_windows)}}


def tolerances(run_dir, stage, e):
    """Per stage: tolerances of a check on one inference and on n_verify, rarer share from which a bit is watched."""
    out = {}
    for s in dict.fromkeys(stage):
        R = [np.load(run_dir / "records" / f"dev_{b}.npz") for b in np.nonzero(stage == s)[0]]
        q = lambda key, a: float(np.quantile(np.concatenate([r[key] for r in R]), 1.0 - a, method="inverted_cdf"))  # noqa: E731
        out[s] = {"one": q("one", e.alpha_check), "many": q("many", e.alpha_verify), **{f"bits_{w}": q(f"bits_{w}", e.alpha_bits) for w in e.bit_windows}}
    return out


def tile_job(bi, b, D, e, e17c, e15, e14, run17, tol, lim, rlim):
    st = b[0].split(".")[0]
    tol, w, nv = tol[st], e15.window, e.n_verify
    N, K, nT, nP = e15.eval_runs[0] * e15.eval_runs[1], b[3] // e14.m, len(e.t), len(POLICIES)
    rec = {"reports": np.zeros((nT, e.chips, nP, K), np.int32), "caught": np.zeros((nT, e.chips, nP, K), np.int32),
           "declared": np.zeros((nT, e.chips, nP, K), np.int32),
           "t_caught": np.full((nT, e.fault_chips, len(FAULTS), nP), -1, np.int32), "t_declared": np.full((nT, e.fault_chips, len(FAULTS), nP), -1, np.int32),
           "burst": np.zeros((nT, e.fault_chips, len(BURST_FAULTS), len(BURSTS), 8, nP), bool)}
    for c in range(e.chips):
        A = make(D, b, bi, c, 1, e15, e14, run17, e17c.seed_base)
        g = A.fp["g"]
        r0 = np.random.default_rng(np.random.SeedSequence([e.seed_base, 4, bi, c]))
        ph_c, ph_p, ph_b = r0.integers(0, e.period_check, K), int(r0.integers(0, e.period_probe)), [int(r0.integers(0, x)) for x in e.bit_windows]
        onset = int(r0.integers(0, 1000))
        starts = np.stack([r0.integers(0, 1000 - L + 1, 8) for L in BURSTS]) + 1000 * np.arange(8)
        for ti, t in enumerate(e.t):
            A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 3, bi, c, ti]))
            k = A.renewed(max(t / 2.0, 1.0), *codes(run17, "use", c, bi, "store", ti, e15.n_learn))
            X, S = codes(run17, "use", c, bi, "use", ti), A.read(t)
            sp = {p: spread_of(k, o) for p, (o, _) in RULE.items()}

            def stream():
                cs, s, cd, ck, _ = A.healthy(X, S, False)
                u = A.statistics(X, cs, s, k, slice(None))
                return cd, {p: u[ALL_OFFSETS.index(o)] / sp[p] for p, (o, _) in RULE.items()}, A.errors(X, cd, ck, k["kappa"]) ** 2

            def probe_report():
                cd, ck = A.convert(A.p[None], S, False, None)
                y = cd[0].astype(float)
                dy = y - float(y @ k["y"]) / max(float(k["y"] @ k["y"]), 1e-12) * k["y"]
                a = np.abs((ck[0] * (A.q * A.stp) - A.sums(cd)[0] - k["P"]) / sp["online_p1"]) > rlim[RENEWAL.index("probe")]
                return a | (np.abs(dy) / max(float(np.abs(k["y"]).mean()), 1e-12) > rlim[RENEWAL.index("column")]).reshape(A.K, A.m).any(axis=1)

            def outcome(z, E2, cd, gg, named):
                """Per policy the reports (inference), whether each is caught and whether it is declared."""
                cols, e_ = e122.cols(A, gg), k["e"][e122.cols(A, gg)]
                E_ = E2[:, cols]
                fails = lambda i: e122.verify(E_, e_, i, tol["many"], nv)  # noqa: E731
                at = {}
                for p, (_, r) in RULE.items():
                    a = e122.first_reports(z[p][:, gg], lim[r, st], w)
                    at[p] = a[a >= 0]
                i = np.arange(ph_c[gg], N, e.period_check)
                at["periodic"] = i[(np.sqrt(E_[i]) > tol["one"] * e_).any(axis=1)]
                at["probe"] = np.arange(ph_p, N, e.period_probe) if named[gg] else np.zeros(0, int)
                sel = slice(gg * A.m, (gg + 1) * A.m)
                for ph, x in zip(ph_b, e.bit_windows):
                    n = (N - ph) // x
                    watch = np.minimum(k["ones"][:, sel], 1.0 - k["ones"][:, sel]) > tol[f"bits_{x}"]
                    at[f"bits_{x}"] = np.nonzero((still(cd[ph:ph + n * x, sel], x, 1, A.m) & watch[None]).any(axis=(1, 2)))[0] * x + ph + x - 1
                at["probe+bits"] = np.sort(np.concatenate([at["probe"], at["bits_100"]]))
                at["online_p1+probe"] = np.sort(np.concatenate([at["online_p1"], at["probe"]]))
                out = {}
                for p, a in at.items():
                    a = np.asarray(a, int)
                    y1 = np.array([fails(i) for i in a], bool)
                    y2 = np.array([y and i + e.delay + nv < N and fails(i + e.delay) for i, y in zip(a, y1)], bool)
                    out[p] = (a, y1, y2)
                return out

            cd0, z0, E0 = stream()
            named = probe_report()
            for gg in range(K):
                for p, (a, y1, y2) in outcome(z0, E0, cd0, gg, named).items():
                    rec["reports"][ti, c, P[p], gg], rec["caught"][ti, c, P[p], gg], rec["declared"][ti, c, P[p], gg] = len(a), y1.sum(), y2.sum()
            if c >= e.fault_chips:
                continue
            for fi, f in enumerate(FAULTS):
                A.fault = f
                cd1, z1, E1 = stream()
                nm = probe_report()
                A.fault = None

                def mixed(on):
                    return {p: np.where(on[:, None], z1[p], z0[p]) for p in z1}, np.where(on[:, None], E1, E0), np.where(on[:, None], cd1, cd0)

                on = np.arange(N) >= onset                                    # the fault appears at a random inference and stays
                z, E2, cd = mixed(on)
                for p, (a, y1, y2) in outcome(z, E2, cd, g, nm).items():
                    ok = a >= onset
                    if (ok & y1).any():
                        rec["t_caught"][ti, c, fi, P[p]] = a[ok & y1][0] + nv - onset
                    if (ok & y2).any():
                        rec["t_declared"][ti, c, fi, P[p]] = a[ok & y2][0] + e.delay + nv - onset
                if f in BURST_FAULTS:
                    for li, L in enumerate(BURSTS):
                        on = np.zeros(N, bool)
                        for s0 in starts[li]:
                            on[s0:s0 + L] = True
                        z, E2, cd = mixed(on)
                        r = outcome(z, E2, cd, g, nm)
                        pr = [i for i, y in zip(r["probe"][0], r["probe"][1]) if y and on[i]]     # the probe sees the fault only while it is there
                        r = {p: [i for i, y in zip(v[0], v[1]) if y] for p, v in r.items()}
                        r["probe"], r["probe+bits"], r["online_p1+probe"] = pr, pr + r["bits_100"], pr + r["online_p1"]
                        for si, s0 in enumerate(starts[li]):
                            for p, v in r.items():
                                rec["burst"][ti, c, BURST_FAULTS.index(f), li, si, P[p]] = any(s0 <= i < s0 + L for i in v)
    return rec


_D = None


def worker(arg):
    kind, i, b, e, e17c, e15, e14, run17, run_dir, tol, lim, rlim = arg
    out = Path(run_dir) / "records" / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = dev_job(i, b, _D, e, e17c, e15, e14, Path(run17)) if kind == "dev" else tile_job(i, b, _D, e, e17c, e15, e14, Path(run17), tol, lim, rlim)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def products(reports_per_inference, e, m=16):
    """Digital products per inference and group: the statistic, the scheduled reads and the checks."""
    check = (m + 1) * 128
    base = {"online_p1": 3.0, "online_dig": 128.0 + 3.0, "periodic": m * 128 / e.period_check, "probe": 0.0, "bits_1000": 0.0, "bits_100": 0.0,
            "probe+bits": 0.0, "online_p1+probe": 3.0}
    return {p: base[p] + reports_per_inference[p] * e.n_verify * check for p in POLICIES}


def tables(run_dir, run17, e, e15, blocks, tiles, checks):
    su = np.array([b[0].split(".")[0] for b in blocks])
    stages = [s for s in STAGES if s in set(su)]
    W = e17.resamples(su, e.n_boot, [e.seed_base, 11, 0])
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in range(len(blocks))]
    layer = [b[0] for b in blocks]
    tw = np.array([tiles[n] / layer.count(n) for n in layer])
    ck = np.array([checks[s] for s in stages], float)
    N = e15.eval_runs[0] * e15.eval_runs[1]
    by_tiles = lambda v: (v[None] * W * tw).sum(axis=1) / (W * tw).sum(axis=1)  # noqa: E731
    rows_h, rows_f, rows_b, V = [], [], [], {}
    for ti, t in enumerate(e.t):
        rate = {}
        for key in ("reports", "caught", "declared"):
            for pi, p in enumerate(POLICIES):
                v = np.array([r[key][ti, :, pi].mean() / N for r in R])       # per inference and healthy group of a tile
                rate[key, p] = np.stack([(W * v)[:, su == s].sum(axis=1) / W[:, su == s].sum(axis=1) for s in stages], axis=1)
        share = ck / ck.sum()
        prod = products({p: float(rate["reports", p][0] @ share) for p in POLICIES}, e)
        for p in POLICIES:
            row = {"policy": p, "t_rel": t, "products_per_inference_and_group": prod[p]}
            for key in ("reports", "caught", "declared"):
                est, lo, hi = e17.interval(rate[key, p] @ ck, e.level)
                row.update({f"{key}_per_image": est, f"{key}_per_image_lo": lo, f"{key}_per_image_hi": hi})
                V[key, p, ti] = rate[key, p] @ ck
            row["healthy_groups_declared"] = float(np.mean([(r["declared"][ti, :, P[p]] > 0).mean() for r in R]))
            rows_h.append(row)
        for fi, f in enumerate(FAULTS):
            for pi, p in enumerate(POLICIES):
                tc = np.stack([r["t_caught"][ti, :, fi, pi] for r in R])
                td = np.stack([r["t_declared"][ti, :, fi, pi] for r in R])
                row = {"fault": f, "policy": p, "t_rel": t}
                for h in e.horizon:
                    V["caught", f, p, h, ti] = by_tiles(((tc >= 0) & (tc <= h)).mean(axis=1))
                    row[f"caught_{h}"], row[f"caught_{h}_lo"], row[f"caught_{h}_hi"] = e17.interval(V["caught", f, p, h, ti], e.level)
                h = e.horizon[-1]
                V["declared", f, p, h, ti] = by_tiles(((td >= 0) & (td <= h + e.delay)).mean(axis=1))
                row["declared"], row["declared_lo"], row["declared_hi"] = e17.interval(V["declared", f, p, h, ti], e.level)
                x, wt = np.where(tc.ravel() < 0, np.inf, tc.ravel()), np.repeat(tw, tc.shape[1])
                o = np.argsort(x)
                row["median_time_caught"] = float(x[o][np.searchsorted(np.cumsum(wt[o]), 0.5 * wt.sum())])
                rows_f.append(row)
        for fi, f in enumerate(BURST_FAULTS):
            for li, L in enumerate(BURSTS):
                for pi, p in enumerate(POLICIES):
                    V["burst", f, p, L, ti] = by_tiles(np.array([r["burst"][ti, :, fi, li, :, pi].mean() for r in R]))
                    est, lo, hi = e17.interval(V["burst", f, p, L, ti], e.level)
                    rows_b.append({"fault": f, "inferences": L, "policy": p, "t_rel": t, "caught": est, "lo": lo, "hi": hi})
    tp, h = e.t.index(e.t_primary), e.horizon[-1]
    at = f"t/t0 = {e.t_primary:g}"
    claims = [
        ("P1", f"adc_6_1 caught within 100 inferences, online_p1 minus periodic, {at}", V["caught", "adc_6_1", "online_p1", 100, tp] - V["caught", "adc_6_1", "periodic", 100, tp]),
        ("P2", f"adc_6_1 caught within 100 inferences, online_p1 minus bits_100, {at}", V["caught", "adc_6_1", "online_p1", 100, tp] - V["caught", "adc_6_1", "bits_100", 100, tp]),
        ("P3", f"data_line_open caught within {h} inferences, online_p1 minus periodic, {at}",
         V["caught", "data_line_open", "online_p1", h, tp] - V["caught", "data_line_open", "periodic", h, tp]),
        ("P4", f"adc_6_1 present for 100 inferences, online_p1 minus probe+bits, {at}", V["burst", "adc_6_1", "online_p1", 100, tp] - V["burst", "adc_6_1", "probe+bits", 100, tp]),
        ("P5", f"healthy groups per image, declared minus caught, online_p1, {at}", V["declared", "online_p1", tp] - V["caught", "online_p1", tp]),
        ("P6", f"data_line_open caught within 1000 inferences, online_p1 minus bits_100, {at}",
         V["caught", "data_line_open", "online_p1", 1000, tp] - V["caught", "data_line_open", "bits_100", 1000, tp])]
    p_ = [e17.p_value(v) for _, _, v in claims]
    prim = []
    for (pid, what, v), a, b in zip(claims, p_, net14.holm(p_)):
        est, lo, hi = e17.interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": a, "p_holm": b})
    for name, rows in (("healthy", rows_h), ("found", rows_f), ("bursts", rows_b), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rows_h, prim


def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e17", default=E17_RUN, help="run of E17 with its files in partial/")
    ap.add_argument("--out", default="results/E12.3")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e15, e14 = E123Config(), E15Config(), E14Config()
    run17 = (ROOT / args.e17).resolve()
    c17 = json.loads((run17 / "config.json").read_text(encoding="utf-8"))["plan"]
    e17c = E17Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in c17["e17"].items()})
    e15 = dataclasses.replace(e15, eval_runs=tuple(c17["e15"]["eval_runs"]))
    if c17["smoke"]:
        e14 = dataclasses.replace(e14, blocks_per_layer=1)
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261249, t=(1.0, 1e4), chips=min(2, e17c.chips), fault_chips=1, horizon=(100, 1000), delay=500, n_boot=200)
    inputs = [ROOT / "experiments" / n for n in (
        "E12.3/E12_3_confirmation.py", "E12.3/E12_3_config.py", "E12.3/E12_3_protocol.md", "E12.3/independent/e123_check.py", "E17/E17_running_network.py",
        "E17/E17_config.py", "E12.2/E12_2_policies.py", "E12.2/E12_2_config.py", "E14.2/E14_2_faults.py", "E14.2/E14_2_config.py",
        "E15.1/E15_1_group_spread.py", "E15.1/E15_1_config.py", "E15/E15_rule_design.py", "E15/E15_config.py", "E14.1/E14_1_probe_rules.py",
        "E14.1/E14_1_config.py", "E14/E14_workload.py", "E14/E14_config.py")] + [run17 / "limits.csv", ROOT / RENEWAL_LIMITS] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = net14.file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E12.3: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e12_3": dataclasses.asdict(e), "e17_run": run17.name, "policies": POLICIES, "faults": FAULTS, "bursts": BURSTS,
                                  "burst_faults": BURST_FAULTS, "main": MAIN, "smoke": args.smoke}))
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        log = io_utils.get_logger(EXP, ROOT / "logs" / EXP / f"{EXP}_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            log.info("%s run %s: resume refused; plan or inputs differ from config.json", EXP, runstamp)
            return 1
        log.info("%s run %s resumed", EXP, runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp=EXP, suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger(EXP, paths.logs / f"{EXP}_{runstamp}.log")
        log.info("%s run %s starting (smoke=%s, %d policies, %d faults, %d ages)", EXP, runstamp, args.smoke, len(POLICIES), len(FAULTS), len(e.t))
        snap = io_utils.config_snapshot(e, {k: v for k, v in vars(args).items() if k != "e17"}, {"runstamp": runstamp, "plan": plan,
                                                                                               "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    (run_dir / "records").mkdir(exist_ok=True)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    dev, use = J["blocks"]["dev"], J["blocks"]["use"]
    _D = e17.Design(e17c, e14, e15)
    with open(run17 / "limits.csv", newline="", encoding="utf-8") as fh:
        lim = {(r["rule"], r["stage"]): (float(r["running_sum"]), float(r["sum_of_squares"])) for r in csv.DictReader(fh)
               if r["arm"] == MAIN_ARM and r["limits"] == "stage"}
    with open(ROOT / RENEWAL_LIMITS, newline="", encoding="utf-8") as fh:
        rl = {r["comparison"]: float(r["limit"]) for r in csv.DictReader(fh)}
    rlim = [rl[c] for c in RENEWAL]

    def go(kind, bl, tol):
        with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
            todo = [(kind, i, b, e, e17c, e15, e14, str(run17), str(run_dir), tol, lim, rlim) for i, b in enumerate(bl)]
            for i, (tag, sec) in enumerate(pool.imap_unordered(worker, todo)):
                if (i + 1) % 10 == 0 or i + 1 == len(bl):
                    log.info("job %s done (%.0f s); %d of %d, %.0f s since the start", tag, sec, i + 1, len(bl), time.perf_counter() - t0)

    go("dev", dev, None)
    tol = tolerances(run_dir, np.array([b[0].split(".")[0] for b in dev]), e)
    net14.write_csv(run_dir / "tolerances.csv", [{"stage": s, **v} for s, v in tol.items()])
    go("tile", use, tol)
    rows_h, prim = tables(run_dir, run17, e, e15, use, J["tiles"], J["checks"])
    again, old = tile_job(0, use[0], _D, e, e17c, e15, e14, run17, tol, lim, rlim), np.load(run_dir / "records" / "tile_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in rows_h:
        if r["t_rel"] == e.t_primary:
            log.info("%s: %.2f products per inference and group; healthy groups per image reported %.2f, caught %.3f, declared %.3f", r["policy"],
                     r["products_per_inference_and_group"], r["reports_per_image"], r["caught_per_image"], r["declared_per_image"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, runstamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
