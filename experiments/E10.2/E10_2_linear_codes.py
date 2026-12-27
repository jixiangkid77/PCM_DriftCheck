#!/usr/bin/env python3
"""E10.2: the detection bound of one deviating device for every linear code with a given number of check values.

Run from the project root:

    python experiments/E10.2/E10_2_linear_codes.py              (full run)
    python experiments/E10.2/E10_2_linear_codes.py --smoke      (pipeline check: 4 arrays)

Protocol: experiments/E10.2/E10_2_protocol.md. Device models, arrays and row statistics are those of E10.
Outputs per run: results/E10.2/<runstamp>/{config.json, bound.csv, codes.csv, stuck.csv, sampled.csv, primary.csv},
logs/E10.2/E10.2_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from E1_config import E1Config  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E10_config import MODEL_CASES, E10Config  # noqa: E402
from E10_detection_bound import Tables, p_two_sided, solve_dmin, stats_of, t_grid_of, weights  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import start  # noqa: E402
from E10_2_config import CODES, KINDS, E102Config  # noqa: E402

EXP = "E10.2"
INPUTS = ("experiments/E10.2/E10_2_linear_codes.py", "experiments/E10.2/E10_2_config.py", "experiments/E10.2/E10_2_protocol.md",
          "experiments/E10.2/independent/e102_check.py", "experiments/E10/E10_detection_bound.py", "experiments/E10/E10_config.py",
          "src/pcm_drift/devices.py")
CASES = [c for c in MODEL_CASES if c[1] == "measured"]


# ---------------------------------------------------------------------------
# the largest mean detection of a code
# ---------------------------------------------------------------------------

class Bound:
    """Largest mean detection over all codes whose coefficients do not depend on the weights. A weight with the variance v and the
    gain y from the other devices of its check values has x = y / (1 + v y) and uses v x of the check values. y does not depend on
    the weight itself, so the mean detection lies below the concave hull of the points (mean of v x, mean of the power) over y."""

    def __init__(self, v, share, e):
        y = np.concatenate([[0.0], np.geomspace(1e-6, 1e6, e.n_gain) / float(share @ v)])
        self.root = np.sqrt(y[:, None] / (1.0 + v[None] * y[:, None]))
        self.used = (v[None] * self.root ** 2) @ share
        self.share = share

    def hull(self, offset, power):
        """Corners of the upper hull; offset: one value, or one per entry of v."""
        p = power(self.root * offset) @ self.share
        keep = []
        for c, q in zip(self.used, p):
            while len(keep) > 1 and (keep[-1][1] - keep[-2][1]) * (c - keep[-2][0]) <= (q - keep[-2][1]) * (keep[-1][0] - keep[-2][0]):
                keep.pop()
            keep.append((c, q))
        return np.array(keep).T

    def at(self, offset, budget, power):
        return np.interp(budget, *self.hull(offset, power))

    def smallest(self, budget, power, target, lo=0.02, hi=50.0):
        """Smallest offset at which the bound reaches the target."""
        a, b = math.log(lo), math.log(hi)
        for _ in range(34):
            mid = 0.5 * (a + b)
            a, b = (a, mid) if self.at(math.exp(mid), budget, power) >= target else (mid, b)
        return math.exp(b)


def usable(kind, scale, v_mean, v_least, m):
    """Largest share of the check values that a code can use: 1 without errors of the check values, else s / (s + D) with the
    mean variance s that the data devices bring into a check value and the smallest variance D of a device pair."""
    s = scale ** 2 / m * v_mean
    return 1.0 if kind == "exact" else s / (s + v_least)


# ---------------------------------------------------------------------------
# codes
# ---------------------------------------------------------------------------

def coefficients(name, m, k, seed):
    """Coefficients (k x m) of the check values of one group, every row of unit length."""
    j = np.arange(m)
    if name == "one":
        B = np.ones((1, m))
    elif name.startswith("first_"):
        B = (j < int(name[6:]))[None].astype(float)
    elif name == "linear":
        B = (j + 1.0)[None]
    elif name == "one_and_linear":
        B = np.stack([np.ones(m), j + 1.0])
    elif name == "walsh":
        B = np.array([[(-1.0) ** bin(i & x).count("1") for x in j] for i in range(k)])
    else:
        B = np.random.default_rng(np.random.SeedSequence([seed, 1])).standard_normal((k, m))
    return B / np.linalg.norm(B, axis=1, keepdims=True)


def column_gain(w, B, v_of, v_data, exact):
    """x_j / delta^2 of every weight for check columns: w (rows, columns), B (check columns, columns of a group)."""
    k, m = B.shape
    out = np.empty_like(w)
    for g in range(w.shape[1] // m):
        s = slice(g * m, (g + 1) * m)
        S = np.einsum("aj,ij,bj->iab", B, v_data[:, s], B)
        if not exact:
            S[:, range(k), range(k)] += v_of(np.clip(w[:, s] @ B.T, -1.0, 1.0))
        out[:, s] = np.einsum("aj,iab,bj->ij", B, np.linalg.inv(S), B)
    return out


def both_gain(w, B, v_of, v_data, exact):
    """The same for check columns over the columns and check rows over the rows, both with the coefficients B (1, m)."""
    m, b = B.shape[1], B[0]
    out = np.empty_like(w)
    for h in range(w.shape[0] // m):
        for g in range(w.shape[1] // m):
            bl = (slice(h * m, (h + 1) * m), slice(g * m, (g + 1) * m))
            v, ww = v_data[bl], w[bl]
            S = np.zeros((2 * m, 2 * m))
            S[range(m), range(m)] = v @ b ** 2 + (0.0 if exact else v_of(np.clip(ww @ b, -1.0, 1.0)))
            S[range(m, 2 * m), range(m, 2 * m)] = b ** 2 @ v + (0.0 if exact else v_of(np.clip(b @ ww, -1.0, 1.0)))
            S[:m, m:] = v * b[None] * b[:, None]
            S[m:, :m] = S[:m, m:].T
            P = np.linalg.pinv(S, rcond=1e-12, hermitian=True) if exact else np.linalg.inv(S)
            out[bl] = b[None] ** 2 * np.diag(P)[:m, None] + b[:, None] ** 2 * np.diag(P)[None, m:] + 2.0 * b[None] * b[:, None] * P[:m, m:]
    return out


def gain(code, scale, exact, w, v_of, v_data, e10, seed):
    _, direction, m, k, coef = code
    B = coefficients(coef, m, k, seed) * scale / math.sqrt(e10.m)
    if direction == "both":
        return both_gain(w, B, v_of, v_data, exact)
    if direction == "row":
        return column_gain(w.T, B, v_of, v_data.T, exact).T
    return column_gain(w, B, v_of, v_data, exact)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def sampled_rows(e, e10, st, tab, w, t, i_t, za):
    """Devices of array 0 drawn from their own laws: share of alarms of the best normal test without and with the offset."""
    rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, i_t]))
    h, Ve = tab.at(t)
    v_of = lambda y: np.interp(y, tab.v, Ve)  # noqa: E731
    h_of = lambda y: np.interp(y, tab.v, h)  # noqa: E731
    v_data, kind = v_of(w), e.sampled_kind
    codes = [c for c in CODES if c[0] in e.sampled_codes]
    parts = {}
    for code in codes:
        _, _, m, k, coef = code
        B = coefficients(coef, m, k, e.seed_base) * kind[1] / math.sqrt(e10.m)
        G = np.zeros((k * (e10.C // m), e10.C))
        for g in range(e10.C // m):
            G[g * k:(g + 1) * k, g * m:(g + 1) * m] = B
        U = np.clip(w @ G.T, -1.0, 1.0)
        S = np.einsum("aj,ij,bj->iab", G, v_data, G)
        S[:, range(len(G)), range(len(G))] += v_of(U)
        F = np.einsum("iab,bj->iaj", np.linalg.inv(S), G)                                      # filter of every weight
        x = np.einsum("aj,iaj->ij", G, F)
        parts[code[0]] = (G, U, F, x, np.zeros(3))
    draw = lambda y: np.stack(st.targets(y))  # noqa: E731
    n, left = 100, e.n_sampled
    while left > 0:
        n = min(n, left)
        left -= n
        gd = np.broadcast_to(draw(w)[:, None], (2, n) + w.shape)
        L = st.sample(gd, t, gd.shape, rng)
        dev = L[0] - L[1] - h_of(w)[None]                                                      # error of every stored weight
        for name, (G, U, F, x, acc) in parts.items():
            gu = np.broadcast_to(draw(U)[:, None], (2, n) + U.shape)
            Lu = st.sample(gu, t, gu.shape, rng)
            syn = Lu[0] - Lu[1] - h_of(U)[None] - np.einsum("nij,aj->nia", dev, G)
            c = x > 0                                                                               # weights that enter a check value
            T = np.einsum("nia,iaj->nij", syn, F)[:, c] / np.sqrt(x[c])
            d = e.code_offset * np.sqrt(x[c])
            acc += ((np.abs(T) > za).sum(), 0.5 * ((np.abs(T + d) > za).sum() + (np.abs(T - d) > za).sum()), T.size)
    rows = []
    for name, (G, U, F, x, acc) in parts.items():
        rows.append({"case": st_name(st), "t_rel": t, "code": name, "check_values": kind[0], "scale": kind[1], "weights_covered": float((x > 0).mean()), "draws": int(acc[2]),
                     "false_alarms": acc[0] / acc[2], "detection": acc[1] / acc[2], "detection_normal": float(p_two_sided(e.code_offset * np.sqrt(x[x > 0]), za).mean())})
    return rows


def st_name(st):
    return next(c[0] for c in CASES if c[2] == st.dev.name and c[3] == st.g_min)


def random_codes(e):
    """R1: the budget of codes with random size, coefficients, variances and check errors. Largest relative error of the
    identity and of x = y / (1 + v y), largest budget used over the number of check values, largest v_j x_j."""
    rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 3]))
    err, used, single = 0.0, 0.0, 0.0
    for i in range(e.n_random_codes):
        n = int(rng.integers(2, 65))
        q = int(rng.integers(1, n + 1))
        B, v = rng.standard_normal((q, n)) * rng.random((q, n)) ** 3, rng.random(n) + 1e-3
        D = np.zeros(q) if i % 4 == 0 else rng.random(q) * 0.2
        P = np.linalg.inv(np.diag(D) + (B * v) @ B.T)
        vx = v * np.einsum("aj,ab,bj->j", B, P, B)
        if i % 4:                                                                                  # with errors of the check values: one weight left out
            j = int(rng.integers(n))
            y = B[:, j] @ np.linalg.inv(np.diag(D) + (B * v) @ B.T - v[j] * np.outer(B[:, j], B[:, j])) @ B[:, j]
            err = max(err, abs(y / (1.0 + v[j] * y) * v[j] - vx[j]) / max(vx[j], 1e-12))
        err = max(err, abs(vx.sum() - (q - np.trace(P * D[None]))) / q)
        used, single = max(used, vx.sum() / q), max(single, vx.max())
    return err, used, single


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E10.2")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    e = E102Config()
    if args.smoke:
        e = dataclasses.replace(e, seed_base=20261349, n_arrays=4, n_sampled=200, n_random_codes=40)
    e10, p = E10Config(), physics_params(E1Config())
    h0 = net14.file_hashes([ROOT / x for x in INPUTS])
    plan = json.loads(json.dumps({"e10_2": dataclasses.asdict(e), "codes": CODES, "kinds": KINDS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(CASES)} device models, {len(CODES)} codes, {e.n_arrays} arrays")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    za, z1 = float(ndtri(1.0 - e.alpha / 2.0)), float(ndtri(1.0 - e.alpha))
    d_star = solve_dmin(lambda d: float(p_two_sided(d, za)), e.target)[0]
    W = np.stack([weights(e10, a) for a in range(e.n_arrays)])
    two, one = (lambda d: p_two_sided(d, za)), (lambda d: ndtr(d - z1))
    bound, codes, stuck, sampled = [], [], [], []
    for case in CASES:
        st, ages = stats_of(case, e10, p), t_grid_of(case, e10)
        tab = Tables(st, e10)
        half = (len(tab.v) - 1) // 2
        every = half // e.n_weight                                                               # |w| on n_weight + 1 values of the table
        share = np.bincount(np.rint(np.abs(W) * e.n_weight).astype(int).ravel(), minlength=e.n_weight + 1) / W.size
        for i_t, t in enumerate(ages):
            h, Ve = tab.at(t)
            v, v_mean = Ve[half::every], float(np.interp(W, tab.v, Ve).mean())
            B = Bound(v, share, e)
            top = {d: B.hull(d, two) for d in e.offsets}
            m1 = tab.dev_mv(t)[0][::every]
            dev = {"high device stuck low": np.abs(st.g_min - m1), "high device stuck high": np.abs(1.0 - m1),
                   "low device stuck low": np.full(len(v), abs(st.g_min - m1[0])), "low device stuck high": np.full(len(v), abs(1.0 - m1[0]))}
            v_of = lambda y: np.interp(y, tab.v, Ve)  # noqa: E731
            Vd, everywhere = v_of(W), case[0] == CASES[0][0] or i_t in (0, len(ages) - 1)
            used = {}
            for code in CODES if everywhere else CODES[:1]:
                for kind, scale in KINDS:
                    x = np.stack([gain(code, scale, kind == "exact", W[a], v_of, Vd[a], e10, e.seed_base) for a in range(e.n_arrays)])
                    det = p_two_sided(e.code_offset * np.sqrt(x), za)
                    per = det.mean(axis=(0, 2)) if code[1] == "row" else det.mean(axis=(0, 1))                # per row for sums over rows, else per column
                    dm, fl = (float("inf"), "inf") if (x <= 0).any() else solve_dmin(lambda d: float(p_two_sided(d * np.sqrt(x), za).mean()), e.target)
                    codes.append({"case": case[0], "t_rel": t, "code": code[0], "check_values": kind, "scale": scale, "used": float((Vd * x).mean()) * e10.m,
                                  "mean_detection": float(det.mean()), "standard_error": float(det.mean(axis=(1, 2)).std(ddof=1) / math.sqrt(e.n_arrays)),
                                  "weakest_line": float(per.min()), "strongest_line": float(per.max()), "weakest_weight": float(det.min()),
                                  **{f"mean_detection_{d:g}": float(p_two_sided(d * np.sqrt(x), za).mean()) for d in e.offsets if d != e.code_offset}, "dmin_mean": dm, "dmin_mean_flag": fl})
                    if code[0] == "sum_16":
                        used[(kind, scale)] = codes[-1]["used"]
            for kind, scale in KINDS:
                for use in ("any", "plain") if kind == "devices" else ("any",):
                    u = usable(kind, scale, v_mean, float(Ve.min()), e10.m) if use == "any" else used[(kind, scale)]
                    for red in e.redundancy:
                        row = {"case": case[0], "t_rel": t, "redundancy": red, "check_values": kind, "scale": scale, "use": use, "pair_variance": v_mean, "used": u,
                               "dmin_every": d_star * math.sqrt(max(v_mean / (red * u), float(v.max()))), "dmin_mean": B.smallest(red * u, two, e.target)}
                        row.update({f"mean_detection_{d:g}": float(np.interp(red * u, *top[d])) for d in e.offsets})
                        bound.append(row)
                    row = {"case": case[0], "t_rel": t, "redundancy": 1.0 / e10.m, "check_values": kind, "scale": scale, "use": use}
                    for name, d in dev.items():
                        row[name + ", mean offset"], row[name] = float(share @ d), float(B.at(d, u / e10.m, one))
                    stuck.append(row)
            if case[0] == CASES[0][0] and i_t in (0, len(ages) - 1):
                sampled += sampled_rows(e, e10, st, tab, W[0], t, i_t, za)
        log.info("%s done, %.0f s", case[0], time.perf_counter() - t0)
        for name, rows in (("bound", bound), ("codes", codes), ("stuck", stuck), ("sampled", sampled)):
            net14.write_csv(run_dir / f"{name}.csv", rows)
    # claims
    key = lambda r: (r["case"], r["t_rel"], r["check_values"], r["scale"])  # noqa: E731
    top = {key(r) + (r["use"],): r["mean_detection_1"] for r in bound if r["redundancy"] == 1.0 / e10.m}
    plain = {key(r): r["mean_detection"] for r in codes if r["code"] == "sum_16"}
    k1 = max((k for k in plain if k[2] == "exact"), key=lambda k: top[k + ("any",)] - plain[k])
    r2 = max(codes, key=lambda r: r["mean_detection"] - top[key(r) + ("any",)])
    r3 = max((r for r in codes if r["code"] != "sum_16"), key=lambda r: r["mean_detection"] - plain[key(r)])
    v1, v2, v3 = top[k1 + ("any",)] - plain[k1], r2["mean_detection"] - top[key(r2) + ("any",)], r3["mean_detection"] - plain[key(r3)]
    r4 = max((r for r in codes if r["check_values"] == "devices" and r["code"] != "sum_16"), key=lambda r: r["mean_detection"] - top[key(r) + ("plain",)])
    v4 = r4["mean_detection"] - top[key(r4) + ("plain",)]
    prim = [{"claim": "P1", "quantity": "one exact check value per 16 weights, offset of 1: bound of the mean detection of any code minus the plain sum, largest over models and ages", "value": v1, "at": " ".join(map(str, k1)), "holds": v1 < 0.05},
            {"claim": "P2", "quantity": "mean detection of a tested code minus its bound, largest over codes, models, ages and check values", "value": v2, "at": " ".join(map(str, (r2["code"],) + key(r2))), "holds": v2 <= 0.002},
            {"claim": "P3", "quantity": "mean detection of a tested code minus that of the plain sum with the same check values, largest", "value": v3, "at": " ".join(map(str, (r3["code"],) + key(r3))), "holds": v3 < 0.07},
            {"claim": "reported", "quantity": "mean detection of a tested code minus the hull at the use of the plain sum, largest", "value": v4, "at": " ".join(map(str, (r4["code"],) + key(r4))), "holds": ""}]
    net14.write_csv(run_dir / "primary.csv", prim)
    for r in prim:
        log.info("%s: %s: %+.4f (%s)" + (", holds: %s" if r["holds"] != "" else "%s"), r["claim"], r["quantity"], r["value"], r["at"], r["holds"])
    for r in bound:
        if r["case"] == CASES[0][0] and r["redundancy"] == 1.0 / e10.m:
            log.info("%s, t/t0 %g, one check value per 16 weights, %s, scale %g, use %s %.3f: hull of the mean detection of an offset of 1 %.3f, plain sum %.3f, every device from %.2f", r["case"], r["t_rel"],
                     r["check_values"], r["scale"], r["use"], r["used"], r["mean_detection_1"], plain[key(r)], r["dmin_every"])
    with open(ROOT / "results/E10/20261220_0851/dmin.csv", newline="", encoding="utf-8") as fh:
        e10_rows = {(r["case"], float(r["t_rel"])): float(r["dmin_gauss"]) for r in csv.DictReader(fh) if r["fault"] == "data" and r["read"] == "one_read" and r["design"] == "m16_c1"}
    if not args.smoke:
        dev = max(abs(r["dmin_mean"] / e10_rows[(r["case"], r["t_rel"])] - 1.0) for r in codes if r["code"] == "sum_16" and r["check_values"] == "devices" and r["scale"] == 1.0)
        log.info("R0: smallest deviation of the plain sum against E10, largest relative difference %.1e: %s", dev, "PASS" if dev < 1e-6 else "FAIL")
    err, used, single = random_codes(e)
    log.info("R1: %d random codes: identity within %.1e, budget used at most %.6f of the check values, single weight at most %.6f: %s", e.n_random_codes, err, used, single,
             "PASS" if err < 1e-8 and used <= 1.0 + 1e-8 and single <= 1.0 + 1e-8 else "FAIL")
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
