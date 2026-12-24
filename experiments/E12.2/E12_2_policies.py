#!/usr/bin/env python3
"""E12.2: time until a fault is confirmed, false confirmations and cost of the rule of E15.1, of column
checks at regular intervals with the same number of products, of repeated probe reads, and of a monitor
of the converter bits, for faults that stay and faults that last 50 to 500 inferences.

Run from the project root:

    python experiments/E12.2/E12_2_policies.py              (full run)
    python experiments/E12.2/E12_2_policies.py --smoke      (pipeline check, on development arrays)
    python experiments/E12.2/E12_2_policies.py --resume results/E12.2/<runstamp>

Outputs per run: results/E12.2/<runstamp>/{config.json, tolerances.csv, healthy.csv, found.csv,
bursts.csv, primary.csv, records/{dev_<b>, block_<b>}.npz}, logs/E12.2/E12.2_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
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
from E14_config import E14Config, INPUT_SHA256  # noqa: E402
import E14_workload as net14  # noqa: E402
from E15_config import E15Config  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import OFFSETS as OFFSETS4, SPREADS, E151Config  # noqa: E402
import E15_1_group_spread as e151  # noqa: E402
from E14_2_config import RENEWAL, E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E12_2_config import BURST_FAULTS, BURSTS, FAULTS, LIMITS, MAIN, POLICIES, RENEWAL_LIMITS, E122Config  # noqa: E402

EXP = "E12.2"
DATA = ROOT / "data" / "E14"
BITS = (7, 6, 5, 4)
ONLINE = {"online_p1": "p1", "online_rows": "rows"}


# ---------------------------------------------------------------------------
# one array
# ---------------------------------------------------------------------------

class Array(e142m.Array):
    """E14.2's array with the recomputation of its columns from the stored weights."""

    def __init__(self, Wb, *a):
        super().__init__(Wb, *a)
        self.T_ = np.concatenate([Wb * (1.0 - self.g_min), self.U], axis=1)

    def errors(self, X, cd, ck, kappa):
        """Outputs, scaled by the drift compensation of the renewal, minus the recomputed products."""
        y = np.concatenate([cd * self.q, ck * (self.q * self.stp)], axis=1)
        return kappa * y - X @ self.T_

    def by_group(self, v):
        """Largest value over the 16 data columns and the checksum column of every group."""
        return np.maximum(v[:, :self.C].reshape(len(v), self.K, self.m).max(axis=2), v[:, self.C:])

    def renewed(self, t, Xl, Xt):
        """A renewal without a fault, with the column errors and the bit shares of its test inferences."""
        rd, kept = self.read, []

        def read(age):
            kept.append(rd(age))
            return kept[-1]
        self.read = read
        try:
            k, _ = self.renewal(t, Xl, Xt)
        finally:
            self.read = rd
        cd, ck = self.convert(Xt, kept[1], False, None)
        e2 = (self.errors(Xt, cd, ck, k["kappa"]) ** 2).mean(axis=0)
        same = np.concatenate([np.full(self.C, e2[:self.C].mean()), np.full(self.K, e2[self.C:].mean())])
        k["e"] = np.sqrt(0.5 * (e2 + same))                                   # as the spread of the statistic: half its own, half pooled
        k["ones"] = np.stack([((cd >> b) & 1).mean(axis=0) for b in BITS])
        return k


def first_reports(u, lim, w):
    """Per window and column of the statistic over its spread: the inference at which the running sum or
    the sum of squares passes its limit, -1 if neither does."""
    n = len(u) // w
    z = u.reshape((n, w) + u.shape[1:])
    hit = (np.abs(np.cumsum(z, axis=1)) > lim[0] * w) | (np.cumsum(z * z, axis=1) > lim[1] * w)
    at = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    return np.where(at >= 0, at + (np.arange(n) * w).reshape((n,) + (1,) * (at.ndim - 1)), -1)


def verify(E2, e, start, tol, n):
    """Whether the root mean square error of a column over the n inferences after start passes tol times
    that of the renewal, in any column. E2: squared errors (inferences x columns)."""
    a = min(start + 1, len(E2) - n)
    return bool((np.sqrt(E2[a:a + n].mean(axis=0)) > tol * e).any())


def spread_of(k, offset):
    return e151.spreads(k["ms"])[SPREADS.index("shrunk"), OFFSETS4.index(offset)]


def cols(A, g):
    return np.r_[g * A.m:(g + 1) * A.m, A.C + g]


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def dev_job(bi, prep, e15, e14, e9, e):
    """Healthy development arrays: the statistics of the checks on one and on n_verify inferences, and the
    bits that did not change in a window, against their rarer value in the test inferences."""
    one, many, bits = [], [], []
    for d in range(min(4, len(prep[f"Xl{bi}"]))):
        X = {k_: prep[f"{k_}{bi}"][d] / 255.0 for k_ in ("Xl", "Xc")}
        Xl, Xt, Xc = X["Xl"][:e15.n_learn], X["Xl"][e15.n_learn:], X["Xc"]
        A = Array(prep[f"W{bi}"].astype(np.float64), Xl, MODELS[e14.model], e15, e14, e9, np.random.SeedSequence([e.seed_base, 2, bi, d]))
        for t in [t for t in e.t if t > 1.0]:
            k = A.renewed(t / 2.0, Xl, Xt)
            cd, ck = A.convert(Xc, A.read(t), False, None)
            r = A.errors(Xc, cd, ck, k["kappa"]) / k["e"]
            one.append(A.by_group(np.abs(r)).ravel())
            r2 = (r ** 2).reshape(-1, e.n_verify, r.shape[1]).mean(axis=1)
            many.append(A.by_group(np.sqrt(r2)).ravel())
            rare = np.minimum(k["ones"], 1.0 - k["ones"])
            B = np.stack([(cd >> b) & 1 for b in BITS]).reshape(len(BITS), -1, e.bit_window, A.C)
            still = B.min(axis=2) == B.max(axis=2)
            bits.append(np.where(still, rare[:, None], -1.0).max(axis=(0, 2)))
    q = lambda v, a: np.sort(np.concatenate(v))[-max(1, int(np.ceil(50 * a * sum(map(len, v))))):]  # noqa: E731
    return {"one": q(one, e.alpha_check), "many": q(many, e.alpha_verify), "n_one": np.array(sum(map(len, one))),
            "n_many": np.array(sum(map(len, many))), "bits": np.concatenate(bits)}


def tolerances(run_dir, nd, e):
    """Pooled over the development arrays: the tolerances of a check on one inference and on n_verify, and
    the smallest rarer share that the monitor of the bits watches."""
    R = [np.load(run_dir / "records" / f"dev_{b}.npz") for b in range(nd)]
    out = []
    for key, a in (("one", e.alpha_check), ("many", e.alpha_verify)):
        v, n = np.sort(np.concatenate([r[key] for r in R]))[::-1], int(sum(int(r[f"n_{key}"]) for r in R))
        out.append(float(v[int(np.floor(a * n))]))                            # at most a n values are larger
        if any(r[key].min() > out[-1] for r in R):
            raise RuntimeError(f"tolerance {key}: values above it were not kept")
    out.append(float(np.quantile(np.concatenate([r["bits"] for r in R]), 1.0 - e.alpha_bits)))
    return out


def block_job(bi, prep, lim, rlim, tol, e15, e151c, e142c, e14, e9, e):
    """Times of the first confirmation (-1: none) per policy for every fault and array, reports and
    confirmations in healthy groups, confirmations of intermittent faults."""
    tol1, tolv, rare_min = tol
    nT, D, nP, N = len(e.t), e.draws, len(POLICIES), prep[f"Xe{bi}"].shape[1]
    K, w, nv = prep[f"W{bi}"].shape[1] // e14.m, e15.window, e.n_verify
    rec = {"found": np.full((nT, D, len(FAULTS), nP), -1, np.int32), "reports": np.zeros((nT, D, nP, K), np.int32),
           "false": np.zeros((nT, D, nP, K), np.int32), "healthy_found": np.full((nT, D, nP, K), -1, np.int32),
           "burst": np.zeros((nT, D, len(BURST_FAULTS), len(BURSTS), 8, nP), bool)}
    P = {p: i for i, p in enumerate(POLICIES)}
    for d in range(D):
        X = {k_: prep[f"{k_}{bi}"][d] / 255.0 for k_ in ("Xl", "Xe")}
        Xl, Xt, Xe = X["Xl"][:e15.n_learn], X["Xl"][e15.n_learn:], X["Xe"]
        A = Array(prep[f"W{bi}"].astype(np.float64), Xl, MODELS[e14.model], e15, e14, e9, np.random.SeedSequence([e151c.seed_base, 1, bi, d]))
        A.fp = e142m.sites(bi, d, A.R, A.K, A.m, e151c, e142c)
        g = A.fp["g"]
        rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 4, bi, d]))
        ph_c, ph_p, ph_b = rng.integers(0, e.period_check * 4, K), int(rng.integers(0, e.period_probe)), int(rng.integers(0, e.bit_window))
        starts = np.stack([rng.integers(0, 1000 - L + 1, 8) for L in BURSTS]) + 1000 * np.arange(8)
        for ti, t in enumerate(e.t):
            k = A.renewed(max(t / 2.0, 1.0), Xl, Xt)
            S = A.read(t)

            def stream(sel):
                """Codes, statistics over their spread and squared column errors of the groups sel."""
                c, s, cd, ck, _ = A.healthy(Xe, S, False)
                u = A.statistics(Xe, c, s, k, slice(None))[e151.OI]
                E2 = A.errors(Xe, cd, ck, k["kappa"]) ** 2
                z = {o: (u[OFFSETS4.index(o)] / spread_of(k, o))[:, sel] for o in ONLINE.values()}
                return cd, z, E2

            def probe_report():
                """Groups named by the comparison of the probe read in use with that of the renewal."""
                cd, ck = A.convert(A.p[None], S, False, None)
                y = cd[0].astype(float)
                r = ck[0] * (A.q * A.stp) - A.sums(cd)[0]
                dy = y - float(y @ k["y"]) / max(float(k["y"] @ k["y"]), 1e-12) * k["y"]
                a = np.abs((r - k["P"]) / spread_of(k, "p1")) > rlim[RENEWAL.index("probe")]
                b = (np.abs(dy) / max(float(np.abs(k["y"]).mean()), 1e-12) > rlim[RENEWAL.index("column")]).reshape(A.K, A.m).any(axis=1)
                return a | b

            def times(z, E2, gg, zi, named, bits):
                """First confirmation and numbers of reports and confirmations per policy in group gg, whose
                statistics are column zi of z; bits: the reports of the monitor."""
                c_, out = cols(A, gg), {}
                ok = lambda i: verify(E2[:, c_], k["e"][c_], i, tolv, nv)  # noqa: E731
                for p, o in ONLINE.items():
                    L = lim[SPREADS.index("shrunk"), OFFSETS4.index(o)]
                    at = first_reports(z[o][:, zi], L, w)
                    out[p] = [(int(i) + nv, ok(int(i))) for i in at[at >= 0]]
                bad = (np.sqrt(E2[:, c_]) > tol1 * k["e"][c_]).any(axis=1)
                for p, m in (("periodic", 1), ("periodic_quarter", 4)):
                    at = np.arange(ph_c[gg] % (m * e.period_check), N, m * e.period_check)
                    out[p] = [(int(i) + nv, ok(int(i))) for i in at if bad[i]]
                out["probe"] = [(i + nv, ok(i)) for i in range(ph_p, N, e.period_probe)] if named[gg] else []
                out["bits"] = [(i + nv, ok(i)) for i in bits]
                out["probe+bits"] = sorted(out["probe"] + out["bits"])
                out["online_p1+probe"] = sorted(out["online_p1"] + out["probe"])
                return out

            cd0, z0, E0 = stream(slice(None))
            named = probe_report()
            watch = np.minimum(k["ones"], 1.0 - k["ones"]) >= rare_min

            def stuck_bits(cd, sel):
                """Last inferences of the windows in which a watched bit of the columns sel kept one value."""
                out = []
                for a in range(ph_b, N - e.bit_window + 1, e.bit_window):
                    q = cd[a:a + e.bit_window, sel]
                    v = np.stack([((q >> b) & 1).mean(axis=0) for b in BITS])
                    if (((v == 0) | (v == 1)) & watch[:, sel]).any():
                        out.append(a + e.bit_window - 1)
                return out

            for gg in range(A.K):
                r = times(z0, E0, gg, gg, named, stuck_bits(cd0, slice(gg * A.m, (gg + 1) * A.m)))
                for p, v in r.items():
                    yes = [i for i, y in v if y]
                    rec["reports"][ti, d, P[p], gg], rec["false"][ti, d, P[p], gg] = len(v), len(yes)
                    rec["healthy_found"][ti, d, P[p], gg] = min(yes) if yes else -1
            for fi, f in enumerate(FAULTS):
                A.fault = f
                cd, z, E2 = stream(slice(g, g + 1))
                nm = probe_report()
                A.fault = None
                r = times(z, E2, g, 0, nm, stuck_bits(cd, slice(g * A.m, (g + 1) * A.m)))
                for p, v in r.items():
                    yes = [i for i, y in v if y]
                    rec["found"][ti, d, fi, P[p]] = min(yes) if yes else -1
                if f in BURST_FAULTS:
                    c_ = cols(A, g)
                    for li, L in enumerate(BURSTS):
                        on = np.zeros(N, bool)
                        for s0 in starts[li]:
                            on[s0:s0 + L] = True
                        zb = {o: np.where(on, z[o][:, 0], z0[o][:, g])[:, None] for o in z}
                        Eb = E0.copy()
                        Eb[np.ix_(on, c_)] = E2[np.ix_(on, c_)]
                        rb = times(zb, Eb, g, 0, nm, [])                    # a burst is shorter than a window of the monitor
                        rb["probe"] = [(i, y) for i, y in rb["probe"] if on[i - nv]]          # the probe is read during the burst
                        rb["probe+bits"], rb["online_p1+probe"] = rb["probe"], rb["online_p1"] + rb["probe"]
                        for si, s0 in enumerate(starts[li]):
                            for p, v in rb.items():
                                rec["burst"][ti, d, BURST_FAULTS.index(f), li, si, P[p]] = any(y and s0 <= i - nv < s0 + L for i, y in v)
    return rec


def worker(arg):
    kind, b, tol, e15, e151c, e142c, e14, e, run_dir = arg
    run_dir = Path(run_dir)
    out = run_dir / "records" / f"{kind}_{b}.npz"
    if out.exists():
        return out.stem, 0.0
    t0 = time.perf_counter()
    if kind == "dev":
        rec = dev_job(b, np.load(run_dir / "partial" / "prep_dev.npz"), e15, e14, E9Config(), e)
    else:
        rec = block_job(b, np.load(run_dir / "partial" / "prep.npz"), e142m.read_limits(), read_renewal_limits(), tol, e15, e151c, e142c, e14,
                        E9Config(), e)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return out.stem, time.perf_counter() - t0


def read_renewal_limits():
    with open(ROOT / RENEWAL_LIMITS, encoding="utf-8") as fh:
        r = {x["comparison"]: float(x["limit"]) for x in csv.DictReader(fh)}
    return [r[n] for n in RENEWAL]


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def products(p, e, R=128, m=16):
    """Products per inference and group without a verification."""
    check, probe = R * m, (m + 1.0) / e.period_probe
    return {"online_p1": 3.0, "online_rows": R + 2.0, "periodic": check / e.period_check, "periodic_quarter": check / (4 * e.period_check),
            "probe": probe, "bits": 0.0, "probe+bits": probe, "online_p1+probe": 3.0 + probe}[p]


def tables(run_dir, e, N, nb, tol):
    write = net14.write_csv
    write(run_dir / "tolerances.csv", [{"quantity": n, "value": v} for n, v in zip(
        ("tolerance_one_inference", f"tolerance_{e.n_verify}_inferences", "rarer_share_of_a_watched_bit"), tol)])
    Z = [dict(np.load(run_dir / "records" / f"block_{b}.npz")) for b in range(nb)]
    bt = e15m.Boot(nb, dataclasses.replace(E15Config(), seed_base=e.seed_base, n_boot=e.n_boot, level=e.level))
    mean = lambda v: (bt.W @ np.asarray(v, float).reshape(nb, -1).mean(axis=1)) / bt.W.sum(axis=1)  # noqa: E731
    rows_h, rows_f, rows_b, keep = [], [], [], {}
    for ti, pi in np.ndindex(len(e.t), len(POLICIES)):
        p, base = POLICIES[pi], {"policy": POLICIES[pi], "t_rel": e.t[ti]}
        per, fc = (np.array([z[k_][ti, :, pi].mean() for z in Z]) for k_ in ("reports", "false"))
        fg = np.array([(z["healthy_found"][ti, :, pi] >= 0).mean() for z in Z])
        a, b, c = bt.ci(mean(per) * (1e3 / N)), bt.ci(mean(fc) * (1e6 / N)), bt.ci(mean(fg))
        extra = a[0] / 1e3 * e.n_verify * 2048
        rows_h.append({**base, "reports_per_1000": a[0], "reports_per_1000_lo": a[1], "reports_per_1000_hi": a[2],
                       "false_confirmations_per_1e6": b[0], "false_confirmations_per_1e6_lo": b[1], "false_confirmations_per_1e6_hi": b[2],
                       "healthy_groups_confirmed": c[0], "healthy_groups_confirmed_lo": c[1], "healthy_groups_confirmed_hi": c[2],
                       "products_per_inference_and_group": products(p, e) + extra, "of_these_verification": extra,
                       "share_of_the_groups_analog_products": (products(p, e) + extra) / 2048,
                       "probe_reads_per_1000": 1e3 / e.period_probe if "probe" in p else 0.0})
        for fi, f in enumerate(FAULTS):
            T = np.stack([z["found"][ti, :, fi, pi] for z in Z])                                     # blocks x draws
            r = {"fault": f, **base}
            for h in e.horizon:
                v = mean((T >= 0) & (T < h))
                keep[(f, p, e.t[ti], h)] = v
                a = bt.ci(v)
                r.update({f"found_{h}": a[0], f"found_{h}_lo": a[1], f"found_{h}_hi": a[2]})
            q = np.where(T >= 0, T, np.inf).ravel()
            r["median_time"] = float(np.median(q)) if np.isfinite(np.median(q)) else ""
            rows_f.append(r)
        for fi, li in np.ndindex(len(BURST_FAULTS), len(BURSTS)):
            v = mean(np.stack([z["burst"][ti, :, fi, li, :, pi] for z in Z]))
            keep[("burst", BURST_FAULTS[fi], p, e.t[ti], BURSTS[li])] = v
            a = bt.ci(v)
            rows_b.append({"fault": BURST_FAULTS[fi], "inferences": BURSTS[li], **base, "confirmed": a[0], "confirmed_lo": a[1], "confirmed_hi": a[2]})
    tp = e.t_primary
    F, B = lambda f, p, h: keep[(f, p, tp, h)], lambda f, p, L: keep[("burst", f, p, tp, L)]  # noqa: E731
    at = f"t/t0 = {tp:g}"
    hs = e.horizon
    claims = [("P1", f"adc_6_1 confirmed within {hs[0]} inferences, online_p1 minus periodic, {at}", F("adc_6_1", "online_p1", hs[0]) - F("adc_6_1", "periodic", hs[0])),
              ("P2", f"data_line_open confirmed within {hs[-1]} inferences, online_p1 minus periodic, {at}",
               F("data_line_open", "online_p1", hs[-1]) - F("data_line_open", "periodic", hs[-1])),
              ("P3", f"data_line_open confirmed within {hs[-1]} inferences, {MAIN} minus periodic, {at}",
               F("data_line_open", MAIN, hs[-1]) - F("data_line_open", "periodic", hs[-1])),
              ("P4", f"adc_6_1 present for 100 inferences, online_p1 minus periodic, {at}", B("adc_6_1", "online_p1", 100) - B("adc_6_1", "periodic", 100)),
              ("P5", f"adc_5_1 confirmed within {hs[-1]} inferences, {MAIN} minus online_p1, {at}", F("adc_5_1", MAIN, hs[-1]) - F("adc_5_1", "online_p1", hs[-1])),
              ("P6", f"adc_6_1 confirmed within {hs[1]} inferences, {MAIN} minus probe+bits, {at}", F("adc_6_1", MAIN, hs[1]) - F("adc_6_1", "probe+bits", hs[1]))]
    p = [bt.test(v) for _, _, v in claims]
    prim = []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        est, lo, hi = bt.ci(v)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p": p_, "p_holm": ph})
    for name, rows in (("healthy", rows_h), ("found", rows_f), ("bursts", rows_b), ("primary", prim)):
        write(run_dir / f"{name}.csv", rows)
    return rows_h, rows_f, rows_b, prim


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E12.2")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e15, e151c, e142c, e14, e = E15Config(), E151Config(), E142Config(), E14Config(), E122Config()
    if args.smoke:
        e15 = dataclasses.replace(e15, seed_base=20261249)
        e151c, e142c = dataclasses.replace(e151c, seed_base=20261247), dataclasses.replace(e142c, seed_base=20261246)
        e14 = dataclasses.replace(e14, blocks_per_layer=1)
        e = dataclasses.replace(e, seed_base=20261245, t=(1.0, 1e4), n_boot=200)
    inputs = [ROOT / "experiments" / n for n in (
        "E12.2/E12_2_policies.py", "E12.2/E12_2_config.py", "E12.2/E12_2_protocol.md", "E12.2/independent/e122_check.py",
        "E14.2/E14_2_faults.py", "E14.2/E14_2_config.py", "E15.1/E15_1_group_spread.py", "E15.1/E15_1_config.py",
        "E15/E15_rule_design.py", "E15/E15_config.py", "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py", "E14/E14_workload.py",
        "E14/E14_config.py", "E11/E11_false_alarm_control.py", "E10/E10_detection_bound.py", "E9/E9_measured_statistics.py",
        "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")] + [ROOT / LIMITS, ROOT / RENEWAL_LIMITS]
    h0 = net14.file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    bad = [n for n, s in INPUT_SHA256.items()
           if not (DATA / n).exists() or hashlib.sha256((DATA / n).read_bytes()).hexdigest() != s]
    if (missing and not args.smoke) or bad:
        print("E12.2: inputs missing or changed: " + ", ".join(missing + bad), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e12_2": dataclasses.asdict(e), "e14_2": dataclasses.asdict(e142c), "e15_1": dataclasses.asdict(e151c),
                                  "e15": dataclasses.asdict(e15), "e14": dataclasses.asdict(e14), "policies": POLICIES, "faults": FAULTS,
                                  "bursts": BURSTS, "burst_faults": BURST_FAULTS, "main": MAIN, "limits": [LIMITS, RENEWAL_LIMITS], "smoke": args.smoke}))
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
        snap = io_utils.config_snapshot(e, vars(args), {"runstamp": runstamp, "plan": plan,
                                                        "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    pj = run_dir / "partial" / "prep.json"
    if not pj.exists():
        dev, dmeta = e15m.prepare(0, e15, e14)
        np.savez(run_dir / "partial" / "prep_dev.npz", **dev)
        fresh, fmeta = (dev, dmeta) if args.smoke else e151.prepare(e151c, e14, e15)
        np.savez(run_dir / "partial" / "prep.npz", **fresh)
        pj.write_text(json.dumps({"dev": dmeta["blocks"], "blocks": fmeta["blocks"]}), encoding="utf-8")
        log.info("inputs ready: %d development blocks, %d blocks (%.0f s)", len(dmeta["blocks"]), len(fmeta["blocks"]), time.perf_counter() - t0)
    meta = json.loads(pj.read_text(encoding="utf-8"))
    nd, nb = len(meta["dev"]), len(meta["blocks"])

    def go(kind, n, tol):
        with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
            for i, (tag, sec) in enumerate(pool.imap_unordered(worker, [(kind, b, tol, e15, e151c, e142c, e14, e, str(run_dir)) for b in range(n)])):
                if (i + 1) % 10 == 0 or i + 1 == n:
                    log.info("job %s done (%.0f s); %d of %d, %.0f s since the start", tag, sec, i + 1, n, time.perf_counter() - t0)

    go("dev", nd, None)
    tol = tolerances(run_dir, nd, e)
    log.info("tolerances: %.3f times the error of the renewal for one inference, %.3f for %d; bits watched from a rarer share of %.3f",
             tol[0], tol[1], e.n_verify, tol[2])
    go("block", nb, tol)
    rows_h, rows_f, rows_b, prim = tables(run_dir, e, e15.eval_runs[0] * e15.eval_runs[1], nb, tol)
    again = block_job(0, np.load(run_dir / "partial" / "prep.npz"), e142m.read_limits(), read_renewal_limits(), tol, e15, e151c, e142c, e14, E9Config(), e)
    old = np.load(run_dir / "records" / "block_0.npz")
    log.info("R2: block 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in rows_h:
        if r["t_rel"] == e.t_primary:
            log.info("%s, no fault: %.3f reports per 1000 inferences and group, %.2f false confirmations per 10^6, %.2f products per inference and group",
                     r["policy"], r["reports_per_1000"], r["false_confirmations_per_1e6"], r["products_per_inference_and_group"])
    for f in FAULTS:
        x = [r for r in rows_f if r["fault"] == f and r["t_rel"] == e.t_primary]
        log.info("%s confirmed within %d / %d / %d: %s", f, *e.horizon, "; ".join(
            f"{r['policy']} " + " ".join(f"{r[f'found_{h}']:.2f}" for h in e.horizon) for r in x))
    for r in rows_b:
        if r["t_rel"] == e.t_primary and r["inferences"] == 100:
            log.info("%s for 100 inferences, %s: confirmed %.3f", r["fault"], r["policy"], r["confirmed"])
    for p_ in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p %.4f, Holm %.4f", p_["id"], p_["claim"], p_["estimate"], p_["lo"], p_["hi"], p_["p"], p_["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, runstamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
